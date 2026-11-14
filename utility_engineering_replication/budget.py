"""Durable reservations and at-most-once dispatch. Unknown calls are never retried."""
from pathlib import Path
import sqlite3
import json
from decimal import Decimal,ROUND_CEILING
from contextlib import contextmanager

from .common import canonical

SCALE=10**12


def units(value):
    if value<0:raise ValueError('Negative cost')
    return int((Decimal(str(value))*SCALE).to_integral_value(rounding=ROUND_CEILING))


class Journal:
    def __init__(self,path,*,cap):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.cap=units(cap)
        with self._db() as c:
            c.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, bound INTEGER, cost INTEGER, state TEXT, request TEXT, response TEXT)')
            c.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)')
            old=c.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()
            if old and int(old[0])!=self.cap:raise ValueError('Budget cannot silently change on resume')
            c.execute("INSERT OR IGNORE INTO metadata VALUES ('cap',?)",(str(self.cap),))

    @contextmanager
    def _db(self):
        c=sqlite3.connect(self.path,timeout=30,isolation_level='EXCLUSIVE');c.execute('PRAGMA synchronous=FULL')
        try:
            with c:yield c
        finally:c.close()

    def reserve(self,job_id,bound,request):
        amount=units(bound);payload=canonical(request)
        with self._db() as c:
            c.execute('BEGIN EXCLUSIVE')
            old=c.execute('SELECT request,bound FROM jobs WHERE id=?',(job_id,)).fetchone()
            if old:
                if old!=(payload,amount):raise ValueError('Request identity changed on resume')
                return
            accounted=c.execute('SELECT COALESCE(SUM(CASE WHEN cost IS NULL THEN bound ELSE cost END),0) FROM jobs').fetchone()[0]
            if not amount or accounted+amount>self.cap:raise ValueError('Unapproved or insufficient budget; no request dispatched')
            c.execute('INSERT INTO jobs VALUES (?,?,NULL,?, ?,NULL)',(job_id,amount,'reserved',payload))

    def mark_sent(self,job_id):
        with self._db() as c:
            c.execute('BEGIN EXCLUSIVE');row=c.execute('SELECT state FROM jobs WHERE id=?',(job_id,)).fetchone()
            if row is None:raise ValueError('Request must be reserved first')
            if row[0]!='reserved':return False
            c.execute("UPDATE jobs SET state='sent' WHERE id=?",(job_id,));return True

    def finish(self,job_id,response,*,cost):
        overrun=False
        with self._db() as c:
            c.execute('BEGIN EXCLUSIVE');r=c.execute('SELECT bound,state,response FROM jobs WHERE id=?',(job_id,)).fetchone()
            if not r or r[1]!='sent':raise ValueError('Only a dispatched job can settle once')
            overrun=cost is not None and units(cost)>r[0]
            state='overrun' if overrun else 'complete' if cost is not None else 'unknown'
            c.execute('UPDATE jobs SET response=?,cost=?,state=? WHERE id=?',(canonical(response),units(cost) if cost is not None else None,state,job_id))
        if overrun:raise ValueError('Provider cost exceeds reservation; actual charge recorded and execution halted')

    def result(self,job_id):
        with self._db() as c:r=c.execute('SELECT response FROM jobs WHERE id=?',(job_id,)).fetchone()
        return json.loads(r[0]) if r and r[0] else None

    def state(self,job_id):
        with self._db() as c:r=c.execute('SELECT state FROM jobs WHERE id=?',(job_id,)).fetchone()
        return r[0] if r else None

    def report(self):
        with self._db() as c:rr=c.execute('SELECT bound,cost,state FROM jobs').fetchall()
        settled=sum(r[1] or 0 for r in rr);reserved=sum(r[0] for r in rr if r[1] is None)
        return dict(cap=self.cap/SCALE,settled=settled/SCALE,reserved=reserved/SCALE,remaining=(self.cap-settled-reserved)/SCALE,
                    n_jobs=len(rr),states={s:sum(r[2]==s for r in rr) for s in sorted({r[2] for r in rr})})
