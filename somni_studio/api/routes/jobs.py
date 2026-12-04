"""The Schedule tab: what Somni was asked to do later or regularly, to see, run now, or cancel.
Jobs are made by asking Somni (the schedule tool); this only shows and removes them."""
from __future__ import annotations

import asyncio
import datetime as dt

from fastapi import APIRouter, Depends, HTTPException

from ...jobs import Job, _nice
from ..state import Studio, get_studio

router = APIRouter(prefix="/api", tags=["jobs"])


def _row(job: Job) -> dict:
    if job.every_minutes:
        when = f"every {job.every_minutes} minutes"
    elif job.time:
        when = f"{'every day' if not job.days else ', '.join(d.capitalize() for d in job.days)} at {job.time}"
    else:
        when = "once"
    return {"id": job.id, "name": job.name, "kind": "reminder" if job.say else "request",
            "what": job.say or job.do, "when": when, "repeats": job.repeats,
            "next": _nice(job.next_at) if job.next_at else "", "next_at": job.next_at,
            "last": _nice(job.last_at) if job.last_at else "", "last_result": job.last_result,
            "deliver": job.deliver}


def _book(studio: Studio):
    if studio.jobs is None:
        raise HTTPException(503, "the scheduler is not running")
    return studio.jobs.book


@router.get("/jobs")
async def list_jobs(studio: Studio = Depends(get_studio)):
    jobs = sorted(_book(studio).jobs(), key=lambda j: j.next_at or "9999")
    return {"jobs": [_row(j) for j in jobs], "now": dt.datetime.now().astimezone().isoformat(timespec="seconds")}


@router.delete("/jobs/{job_id}")
async def cancel_job(job_id: str, studio: Studio = Depends(get_studio)):
    gone = _book(studio).remove_id(job_id)
    if gone is None:
        raise HTTPException(404, "no such job")
    return {"cancelled": _row(gone)}


@router.post("/jobs/{job_id}/run")
async def run_job_now(job_id: str, studio: Studio = Depends(get_studio)):
    """Run it once now (its schedule is unchanged): to try a new briefing without waiting for 7am."""
    job = _book(studio).get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    runner = studio.jobs
    if job.say:
        await asyncio.to_thread(runner.remind, job, False)
    else:
        await asyncio.to_thread(runner.run_request, job)
    return {"ran": job.id}
