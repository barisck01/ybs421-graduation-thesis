-- Drowsiness detection schema for the local Python driver monitoring system.
-- Compatibility note: sessions keep UUID primary keys because the current app
-- writes and queries session IDs explicitly. Other high-volume tables use
-- identity keys for simpler ordering and better insert locality.

create extension if not exists pgcrypto;

create schema if not exists driver_monitoring;

revoke all on schema driver_monitoring from public;
grant usage on schema driver_monitoring to authenticated, service_role;

-- ============================================================================
-- Shared trigger for updated_at columns
-- ============================================================================

create or replace function driver_monitoring.touch_updated_at()
returns trigger
language plpgsql
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

-- ============================================================================
-- Core reference tables
-- ============================================================================

create table if not exists driver_monitoring.drivers (
  id bigint generated always as identity primary key,
  name text not null unique,
  display_name text,
  ear_threshold numeric(6,4),
  mar_threshold numeric(6,4),
  active boolean not null default true,
  notes text,
  source text not null default 'manual',
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists driver_monitoring.devices (
  id bigint generated always as identity primary key,
  device_key text not null unique,
  device_name text not null,
  platform text,
  app_version text,
  os_version text,
  camera_model text,
  hardware_model text,
  location text,
  active boolean not null default true,
  last_seen_at timestamptz,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists driver_monitoring.model_versions (
  id bigint generated always as identity primary key,
  model_name text not null,
  model_family text not null,
  version text not null,
  task_type text not null default 'detect',
  weights_path text,
  weights_hash text,
  input_size integer,
  classes text[] not null default array[]::text[],
  confidence_threshold numeric(5,3),
  active boolean not null default false,
  source_commit text,
  notes text,
  metrics jsonb not null default '{}'::jsonb,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (model_family, version)
);

-- ============================================================================
-- Session table
-- ============================================================================

create table if not exists driver_monitoring.sessions (
  id uuid primary key default gen_random_uuid(),
  session_seq bigint generated always as identity unique,
  driver_id bigint references driver_monitoring.drivers(id) on delete set null,
  device_id bigint references driver_monitoring.devices(id) on delete set null,
  model_version_id bigint references driver_monitoring.model_versions(id) on delete set null,
  driver_name text not null default 'unknown',
  device_name text not null default 'unknown',
  source text not null default 'python_local',
  session_status text not null default 'running'
    check (session_status in ('running', 'completed', 'aborted', 'error')),
  start_time timestamptz not null default now(),
  end_time timestamptz,
  duration_seconds numeric(12,2),
  total_drowsy_count integer not null default 0,
  total_alarm_count integer not null default 0,
  avg_attention_score numeric(6,2),
  avg_ear numeric(6,4),
  risk_score numeric(6,2),
  calibration_frames integer not null default 0,
  calibration_baseline_ear numeric(6,4),
  summary_text text,
  report_text text,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

-- ============================================================================
-- Event and alert tables
-- ============================================================================

create table if not exists driver_monitoring.events (
  id bigint generated always as identity primary key,
  session_id uuid not null references driver_monitoring.sessions(id) on delete cascade,
  driver_id bigint references driver_monitoring.drivers(id) on delete set null,
  device_id bigint references driver_monitoring.devices(id) on delete set null,
  model_version_id bigint references driver_monitoring.model_versions(id) on delete set null,
  artifact_id bigint,
  event_type text not null,
  severity text not null default 'none'
    check (severity in ('none', 'low', 'medium', 'high')),
  event_time timestamptz not null default now(),
  frame_number bigint,
  frame_timestamp_ms integer,
  risk_score numeric(6,2),
  confidence numeric(5,3),
  ear numeric(6,4),
  mar numeric(6,4),
  perclos numeric(6,4),
  attention_score integer check (attention_score is null or (attention_score between 0 and 100)),
  head_pitch numeric(8,3),
  head_yaw numeric(8,3),
  head_roll numeric(8,3),
  blink_rate numeric(8,3),
  blink_duration_ms numeric(10,2),
  gaze_h numeric(8,3),
  gaze_v numeric(8,3),
  heart_rate_bpm numeric(8,2),
  stress_level numeric(6,2),
  emotion text,
  distraction_detected boolean,
  distraction_type text,
  drowsiness_probability numeric(5,3)
    check (drowsiness_probability is null or (drowsiness_probability between 0 and 1)),
  prediction_risk text,
  prediction_recommendation text,
  yolo_detections jsonb not null default '[]'::jsonb,
  details jsonb not null default '{}'::jsonb,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);

create table if not exists driver_monitoring.alerts (
  id bigint generated always as identity primary key,
  session_id uuid not null references driver_monitoring.sessions(id) on delete cascade,
  event_id bigint references driver_monitoring.events(id) on delete set null,
  driver_id bigint references driver_monitoring.drivers(id) on delete set null,
  device_id bigint references driver_monitoring.devices(id) on delete set null,
  alert_type text not null,
  severity text not null default 'medium'
    check (severity in ('none', 'low', 'medium', 'high')),
  alert_state text not null default 'open'
    check (alert_state in ('open', 'acknowledged', 'resolved', 'dismissed')),
  message text,
  triggered_at timestamptz not null default now(),
  acknowledged_at timestamptz,
  resolved_at timestamptz,
  cooldown_seconds integer not null default 0,
  escalation_count integer not null default 0,
  delivery_channel text,
  acknowledged_by text,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

-- ============================================================================
-- Artifact table
-- ============================================================================

create table if not exists driver_monitoring.artifacts (
  id bigint generated always as identity primary key,
  session_id uuid not null references driver_monitoring.sessions(id) on delete cascade,
  event_id bigint references driver_monitoring.events(id) on delete set null,
  alert_id bigint references driver_monitoring.alerts(id) on delete set null,
  driver_id bigint references driver_monitoring.drivers(id) on delete set null,
  device_id bigint references driver_monitoring.devices(id) on delete set null,
  artifact_kind text not null
    check (artifact_kind in ('snapshot', 'frame', 'clip', 'report', 'overlay', 'heatmap', 'json')),
  bucket_name text not null default 'drowsiness-artifacts',
  storage_path text not null unique,
  mime_type text,
  size_bytes bigint,
  sha256 text,
  frame_number bigint,
  captured_at timestamptz not null default now(),
  width integer,
  height integer,
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

drop trigger if exists touch_updated_at_drivers on driver_monitoring.drivers;
create trigger touch_updated_at_drivers
before update on driver_monitoring.drivers
for each row execute function driver_monitoring.touch_updated_at();

drop trigger if exists touch_updated_at_devices on driver_monitoring.devices;
create trigger touch_updated_at_devices
before update on driver_monitoring.devices
for each row execute function driver_monitoring.touch_updated_at();

drop trigger if exists touch_updated_at_model_versions on driver_monitoring.model_versions;
create trigger touch_updated_at_model_versions
before update on driver_monitoring.model_versions
for each row execute function driver_monitoring.touch_updated_at();

drop trigger if exists touch_updated_at_sessions on driver_monitoring.sessions;
create trigger touch_updated_at_sessions
before update on driver_monitoring.sessions
for each row execute function driver_monitoring.touch_updated_at();

drop trigger if exists touch_updated_at_alerts on driver_monitoring.alerts;
create trigger touch_updated_at_alerts
before update on driver_monitoring.alerts
for each row execute function driver_monitoring.touch_updated_at();

drop trigger if exists touch_updated_at_artifacts on driver_monitoring.artifacts;
create trigger touch_updated_at_artifacts
before update on driver_monitoring.artifacts
for each row execute function driver_monitoring.touch_updated_at();

-- ============================================================================
-- Indexes
-- ============================================================================

create index if not exists idx_driver_monitoring_drivers_active_name
  on driver_monitoring.drivers (active, name);

create index if not exists idx_driver_monitoring_devices_active_last_seen
  on driver_monitoring.devices (active, last_seen_at desc);

create index if not exists idx_driver_monitoring_model_versions_family_active
  on driver_monitoring.model_versions (model_family, active, created_at desc);

create index if not exists idx_driver_monitoring_sessions_driver_start
  on driver_monitoring.sessions (driver_id, start_time desc);

create index if not exists idx_driver_monitoring_sessions_device_start
  on driver_monitoring.sessions (device_id, start_time desc);

create index if not exists idx_driver_monitoring_sessions_status_start
  on driver_monitoring.sessions (session_status, start_time desc);

create index if not exists idx_driver_monitoring_sessions_start_time
  on driver_monitoring.sessions (start_time desc);

create index if not exists idx_driver_monitoring_events_session_time
  on driver_monitoring.events (session_id, event_time desc);

create index if not exists idx_driver_monitoring_events_session_type_time
  on driver_monitoring.events (session_id, event_type, event_time desc);

create index if not exists idx_driver_monitoring_events_type_time
  on driver_monitoring.events (event_type, event_time desc);

create index if not exists idx_driver_monitoring_events_severity_time
  on driver_monitoring.events (severity, event_time desc);

create index if not exists idx_driver_monitoring_events_artifact_id
  on driver_monitoring.events (artifact_id);

create index if not exists idx_driver_monitoring_alerts_session_triggered
  on driver_monitoring.alerts (session_id, triggered_at desc);

create index if not exists idx_driver_monitoring_alerts_state_triggered
  on driver_monitoring.alerts (alert_state, triggered_at desc);

create index if not exists idx_driver_monitoring_alerts_severity_triggered
  on driver_monitoring.alerts (severity, triggered_at desc);

create index if not exists idx_driver_monitoring_alerts_event_id
  on driver_monitoring.alerts (event_id);

create index if not exists idx_driver_monitoring_artifacts_session_captured
  on driver_monitoring.artifacts (session_id, captured_at desc);

create index if not exists idx_driver_monitoring_artifacts_event_id
  on driver_monitoring.artifacts (event_id);

create index if not exists idx_driver_monitoring_artifacts_alert_id
  on driver_monitoring.artifacts (alert_id);

create index if not exists idx_driver_monitoring_artifacts_kind_captured
  on driver_monitoring.artifacts (artifact_kind, captured_at desc);

alter table driver_monitoring.events
  add constraint events_artifact_fk
  foreign key (artifact_id) references driver_monitoring.artifacts(id) on delete set null;

-- ============================================================================
-- RLS
-- ============================================================================

alter table driver_monitoring.drivers enable row level security;
alter table driver_monitoring.devices enable row level security;
alter table driver_monitoring.model_versions enable row level security;
alter table driver_monitoring.sessions enable row level security;
alter table driver_monitoring.events enable row level security;
alter table driver_monitoring.alerts enable row level security;
alter table driver_monitoring.artifacts enable row level security;

drop policy if exists drivers_authenticated_read on driver_monitoring.drivers;
create policy drivers_authenticated_read
  on driver_monitoring.drivers
  for select
  to authenticated
  using (true);

drop policy if exists drivers_service_role_manage on driver_monitoring.drivers;
create policy drivers_service_role_manage
  on driver_monitoring.drivers
  for all
  to service_role
  using (true)
  with check (true);

drop policy if exists devices_authenticated_read on driver_monitoring.devices;
create policy devices_authenticated_read
  on driver_monitoring.devices
  for select
  to authenticated
  using (true);

drop policy if exists devices_service_role_manage on driver_monitoring.devices;
create policy devices_service_role_manage
  on driver_monitoring.devices
  for all
  to service_role
  using (true)
  with check (true);

drop policy if exists model_versions_authenticated_read on driver_monitoring.model_versions;
create policy model_versions_authenticated_read
  on driver_monitoring.model_versions
  for select
  to authenticated
  using (true);

drop policy if exists model_versions_service_role_manage on driver_monitoring.model_versions;
create policy model_versions_service_role_manage
  on driver_monitoring.model_versions
  for all
  to service_role
  using (true)
  with check (true);

drop policy if exists sessions_authenticated_read on driver_monitoring.sessions;
create policy sessions_authenticated_read
  on driver_monitoring.sessions
  for select
  to authenticated
  using (true);

drop policy if exists sessions_service_role_manage on driver_monitoring.sessions;
create policy sessions_service_role_manage
  on driver_monitoring.sessions
  for all
  to service_role
  using (true)
  with check (true);

drop policy if exists events_authenticated_read on driver_monitoring.events;
create policy events_authenticated_read
  on driver_monitoring.events
  for select
  to authenticated
  using (true);

drop policy if exists events_service_role_manage on driver_monitoring.events;
create policy events_service_role_manage
  on driver_monitoring.events
  for all
  to service_role
  using (true)
  with check (true);

drop policy if exists alerts_authenticated_read on driver_monitoring.alerts;
create policy alerts_authenticated_read
  on driver_monitoring.alerts
  for select
  to authenticated
  using (true);

drop policy if exists alerts_service_role_manage on driver_monitoring.alerts;
create policy alerts_service_role_manage
  on driver_monitoring.alerts
  for all
  to service_role
  using (true)
  with check (true);

drop policy if exists artifacts_authenticated_read on driver_monitoring.artifacts;
create policy artifacts_authenticated_read
  on driver_monitoring.artifacts
  for select
  to authenticated
  using (true);

drop policy if exists artifacts_service_role_manage on driver_monitoring.artifacts;
create policy artifacts_service_role_manage
  on driver_monitoring.artifacts
  for all
  to service_role
  using (true)
  with check (true);

grant select on driver_monitoring.drivers to authenticated;
grant select on driver_monitoring.devices to authenticated;
grant select on driver_monitoring.model_versions to authenticated;
grant select on driver_monitoring.sessions to authenticated;
grant select on driver_monitoring.events to authenticated;
grant select on driver_monitoring.alerts to authenticated;
grant select on driver_monitoring.artifacts to authenticated;

grant all privileges on driver_monitoring.drivers to service_role;
grant all privileges on driver_monitoring.devices to service_role;
grant all privileges on driver_monitoring.model_versions to service_role;
grant all privileges on driver_monitoring.sessions to service_role;
grant all privileges on driver_monitoring.events to service_role;
grant all privileges on driver_monitoring.alerts to service_role;
grant all privileges on driver_monitoring.artifacts to service_role;

grant usage, select on all sequences in schema driver_monitoring to authenticated, service_role;

alter default privileges in schema driver_monitoring
  grant usage, select on sequences to authenticated, service_role;

-- ============================================================================
-- Notes
-- ============================================================================

-- Storage bucket creation is intentionally skipped here.
-- Supabase storage buckets are safer to provision via the dashboard or API.
