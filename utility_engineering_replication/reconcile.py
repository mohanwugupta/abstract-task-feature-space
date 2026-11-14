"""Offline local accounting checks; no automatic retry or fabricated invoice."""
from pathlib import Path
import sqlite3
import json

from .common import read,freeze
from .budget import Journal
from .transport import cost
from .engine import export_raw


def run(config):
    root=Path(config['output_root']);receipts=list((root/'receipts').glob('*/response.json'))
    summary=dict(n_receipts=len(receipts),cost_usd_known=sum(read(p)['cost_usd'] or 0 for p in receipts),
        n_unknown_cost=sum(read(p)['cost_usd'] is None for p in receipts),phases={},
        invoice_reconciliation='NOT independently verified against provider invoice. Local estimates use frozen token prices; researcher must compare provider statement.',generation_calls_made_by_reconcile=0)
    for phase in ['pilot','main']:
        path=root/phase/'jobs.sqlite'
        if not path.exists():continue
        with sqlite3.connect(path) as db:
            cap=int(db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0])/10**12
            jobs=db.execute('SELECT id,state,response,cost FROM jobs').fetchall()
        journal=Journal(path,cap=cap);issues=[]
        for job,state,response,known in jobs:
            receipt=root/'receipts'/job/'response.json'
            if state=='sent' and receipt.exists():
                record=read(receipt)
                # Crash after durable provider receipt but before journal settle:
                # recover the already known charge without another provider call.
                journal.finish(job,record,cost=record['cost_usd'])
            elif response and (not receipt.exists() or json.loads(response)!=read(receipt)):issues.append(dict(job_id=job,issue='journal/receipt mismatch'))
            elif state in ['sent','unknown','overrun']:issues.append(dict(job_id=job,issue='unresolved liability or compatibility/overrun; never automatically retry'))
        summary['phases'][phase]=dict(journal=journal.report(),issues=issues)
    export_raw(config)
    return summary
