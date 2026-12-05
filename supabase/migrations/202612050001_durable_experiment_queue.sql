-- Durable AVF experiment queue.
-- Jobs are claimed atomically with SKIP LOCKED and recovered after lease expiry.
create table if not exists public.avf_jobs (
    id uuid primary key default gen_random_uuid(),
    experiment_name text not null,
    status text not null default 'queued'
        check (status in ('queued', 'running', 'cancel_requested', 'completed', 'failed', 'cancelled')),
    worker_id text,
    attempts integer not null default 0 check (attempts >= 0),
    max_attempts integer not null default 2 check (max_attempts between 1 and 5),
    lease_expires_at timestamptz,
    heartbeat_at timestamptz,
    last_error text,
    created_at timestamptz not null default now(),
    started_at timestamptz,
    finished_at timestamptz
);

create index if not exists avf_jobs_claim_idx
    on public.avf_jobs (status, created_at)
    where status in ('queued', 'running');

create index if not exists avf_jobs_experiment_idx
    on public.avf_jobs (experiment_name, created_at desc);

create unique index if not exists avf_jobs_one_active_per_experiment
    on public.avf_jobs (experiment_name)
    where status in ('queued', 'running', 'cancel_requested');

alter table public.avf_jobs enable row level security;
revoke all on public.avf_jobs from anon, authenticated;
grant all on public.avf_jobs to service_role;

create or replace function public.enqueue_avf_job(p_experiment_name text)
returns public.avf_jobs
language plpgsql
security definer
set search_path = public
as $$
declare
    v_job public.avf_jobs;
begin
    if nullif(trim(p_experiment_name), '') is null then
        raise exception 'experiment name is required';
    end if;

    select * into v_job
    from public.avf_jobs
    where experiment_name = p_experiment_name
      and status in ('queued', 'running', 'cancel_requested')
    order by created_at desc
    limit 1;

    if found then
        raise exception 'experiment already has an active job';
    end if;

    insert into public.avf_jobs (experiment_name)
    values (p_experiment_name)
    returning * into v_job;

    return v_job;
end;
$$;

create or replace function public.claim_avf_job(
    p_worker_id text,
    p_lease_seconds integer default 180
)
returns setof public.avf_jobs
language plpgsql
security definer
set search_path = public
as $$
declare
    v_job public.avf_jobs;
begin
    if nullif(trim(p_worker_id), '') is null then
        raise exception 'worker id is required';
    end if;
    if p_lease_seconds < 30 or p_lease_seconds > 900 then
        raise exception 'lease must be between 30 and 900 seconds';
    end if;

    update public.avf_jobs
    set status = 'failed',
        last_error = 'Worker lease expired and retry limit was reached.',
        finished_at = now(),
        lease_expires_at = null
    where status = 'running'
      and lease_expires_at < now()
      and attempts >= max_attempts;

    select * into v_job
    from public.avf_jobs
    where (
        status = 'queued'
        or (status = 'running' and lease_expires_at < now() and attempts < max_attempts)
    )
    order by created_at
    for update skip locked
    limit 1;

    if not found then
        return;
    end if;

    update public.avf_jobs
    set status = 'running',
        worker_id = p_worker_id,
        attempts = attempts + 1,
        started_at = coalesce(started_at, now()),
        heartbeat_at = now(),
        lease_expires_at = now() + make_interval(secs => p_lease_seconds),
        last_error = case when v_job.status = 'running'
            then 'Previous worker lease expired; execution will retry from the beginning.'
            else null end
    where id = v_job.id
    returning * into v_job;

    return next v_job;
end;
$$;

create or replace function public.heartbeat_avf_job(
    p_job_id uuid,
    p_worker_id text,
    p_lease_seconds integer default 180
)
returns boolean
language plpgsql
security definer
set search_path = public
as $$
declare
    v_count integer;
begin
    update public.avf_jobs
    set heartbeat_at = now(),
        lease_expires_at = now() + make_interval(secs => p_lease_seconds)
    where id = p_job_id
      and worker_id = p_worker_id
      and status in ('running', 'cancel_requested');
    get diagnostics v_count = row_count;
    return v_count = 1;
end;
$$;

create or replace function public.cancel_avf_job(p_experiment_name text)
returns boolean
language plpgsql
security definer
set search_path = public
as $$
declare
    v_count integer;
begin
    update public.avf_jobs
    set status = case when status = 'queued' then 'cancelled' else 'cancel_requested' end,
        finished_at = case when status = 'queued' then now() else null end
    where experiment_name = p_experiment_name
      and status in ('queued', 'running');
    get diagnostics v_count = row_count;
    return v_count > 0;
end;
$$;

create or replace function public.finish_avf_job(
    p_job_id uuid,
    p_worker_id text,
    p_status text,
    p_error text default null
)
returns boolean
language plpgsql
security definer
set search_path = public
as $$
declare
    v_count integer;
begin
    if p_status not in ('completed', 'failed', 'cancelled') then
        raise exception 'invalid terminal status';
    end if;

    update public.avf_jobs
    set status = case when status = 'cancel_requested' then 'cancelled' else p_status end,
        last_error = p_error,
        finished_at = now(),
        lease_expires_at = null
    where id = p_job_id
      and worker_id = p_worker_id
      and status in ('running', 'cancel_requested');
    get diagnostics v_count = row_count;
    return v_count = 1;
end;
$$;

revoke all on function public.enqueue_avf_job(text) from public, anon, authenticated;
revoke all on function public.claim_avf_job(text, integer) from public, anon, authenticated;
revoke all on function public.heartbeat_avf_job(uuid, text, integer) from public, anon, authenticated;
revoke all on function public.cancel_avf_job(text) from public, anon, authenticated;
revoke all on function public.finish_avf_job(uuid, text, text, text) from public, anon, authenticated;
grant execute on function public.enqueue_avf_job(text) to service_role;
grant execute on function public.claim_avf_job(text, integer) to service_role;
grant execute on function public.heartbeat_avf_job(uuid, text, integer) to service_role;
grant execute on function public.cancel_avf_job(text) to service_role;
grant execute on function public.finish_avf_job(uuid, text, text, text) to service_role;
