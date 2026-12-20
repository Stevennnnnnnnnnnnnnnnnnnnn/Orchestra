"""Restartable deterministic research portfolio with stagnation and resource limits."""
from dataclasses import asdict
import json,time
from pathlib import Path
from .evolve import PROBLEMS,evolve
from .resources import Limits,snapshot
from .store import canonical


def execute_session(store,run,state,limits,rounds=10,seed=1729):
    if not 1<=rounds<=100:raise ValueError('Round bound')
    state=Path(state);deadline=time.monotonic()+limits.seconds;last_check=0
    db=store.db;db.execute('''CREATE TABLE IF NOT EXISTS portfolio_rounds(run TEXT,cycle INTEGER,problem TEXT,child_run TEXT,seed INTEGER,status TEXT,report TEXT,PRIMARY KEY(run,cycle))''')
    project=db.execute('SELECT project FROM runs WHERE id=?',(run,)).fetchone()[0]
    def check():
        nonlocal last_check
        if (state/'STOP').exists() or time.monotonic()>=deadline:raise InterruptedError('Research session stopped')
        if time.monotonic()-last_check>=1:
            host=snapshot(state);last_check=time.monotonic()
            if host['disk_free_bytes']<limits.disk_reserve or (host['ram_available_bytes'] or 0)<limits.ram_reserve+128*1024**2:raise InterruptedError('Resource reserve')
    with db:db.execute('UPDATE runs SET status="running" WHERE id=?',(run,))
    best={};history=[];stalled=0;status='completed'
    for row in db.execute('SELECT * FROM portfolio_rounds WHERE run=? AND status="done" ORDER BY cycle',(run,)):
        report=json.loads(row['report']);history.append(report);previous=best.get(row['problem']);value=report['winner']['fitness']['operations']
        improved=previous is None or value<previous
        best[row['problem']]=min(previous if previous is not None else value,value);stalled=0 if improved else stalled+1
    if stalled>=3:status='stagnated'
    try:
        for cycle in range(len(history),rounds if stalled<3 else len(history)):
            check()
            pending=db.execute('SELECT * FROM portfolio_rounds WHERE run=? AND cycle=?',(run,cycle)).fetchone()
            if pending:
                name=pending['problem'];child=pending['child_run'];child_seed=pending['seed']
            else:
                unseen=[name for name in sorted(PROBLEMS) if name not in best]
                if unseen:name=unseen[0]
                else:
                    # Explore the least recently scheduled problem among equally stagnant strategies.
                    counts={name:sum(r['problem']==name for r in history) for name in PROBLEMS};name=min(counts,key=lambda k:(counts[k],k))
                child_seed=seed+cycle*104729;child=store.run(project,{'kind':'portfolio-child','problem':name,'seed':child_seed})
                with db:db.execute('INSERT INTO portfolio_rounds VALUES(?,?,?,?,?,"pending",NULL)',(run,cycle,name,child,child_seed))
            result=evolve(PROBLEMS[name],store,child,check,child_seed,min(limits.population,32),min(limits.generations,40))
            if not result['verified'] or PROBLEMS[name].evaluate(result['winner']['code'])!=result['winner']['fitness']:raise ValueError('Portfolio winner verification failed')
            value=result['winner']['fitness']['operations'];previous=best.get(name);improved=previous is None or value<previous
            best[name]=min(previous if previous is not None else value,value);stalled=0 if improved else stalled+1
            result['cycle']=cycle;result['improved_portfolio']=improved;result['stagnant_rounds']=stalled
            result=json.loads(canonical(result))  # use the same JSON-normalized representation on first run and resume
            with db:
                db.execute('UPDATE portfolio_rounds SET status="done",report=? WHERE run=? AND cycle=?',(canonical(result),run,cycle))
                db.execute('UPDATE runs SET status="completed" WHERE id=?',(child,))
            history.append(result)
            if stalled>=3:status='stagnated';break
    except (InterruptedError,KeyboardInterrupt):status='paused'
    with db:db.execute('UPDATE runs SET status=? WHERE id=?',(status,run))
    return {'run_id':run,'status':status,'rounds':history,'best_operations':best,'stagnant_rounds':stalled,'hosted_calls':0,'spending_usd':0}
