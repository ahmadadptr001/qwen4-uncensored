-- Run once in the Supabase SQL Editor, as the project owner. Safe to rerun.
-- The browser cannot call the RPCs or change a wallet or a role directly.
begin;
create schema if not exists qwen_private;
revoke all on schema qwen_private from public, anon, authenticated;

create table if not exists qwen_private.profiles (
  user_id uuid primary key references auth.users(id) on delete cascade,
  role text not null default 'user' check (role in ('admin','user')),
  created_at timestamptz not null default now()
);
create table if not exists qwen_private.wallets (
  user_id uuid references qwen_private.profiles(user_id) on delete cascade,
  environment text check (environment in ('sandbox','production')),
  -- Refunds may withdraw already spent credit. Never allow spending debt.
  balance bigint not null default 0,
  primary key(user_id,environment)
);
create table if not exists qwen_private.trials (
  ip_hash text primary key check (ip_hash ~ '^[0-9a-f]{64}$'),
  remaining integer not null default 6000 check (remaining between 0 and 6000)
);
create table if not exists qwen_private.api_keys (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references qwen_private.profiles(user_id) on delete cascade,
  name text not null check (length(name) between 1 and 48),
  digest text unique not null check (digest ~ '^[0-9a-f]{64}$'),
  hint text not null check (length(hint) <= 20),
  created_at timestamptz not null default now(),
  last_used_at timestamptz,
  revoked_at timestamptz
);
create index if not exists qwen_keys_owner on qwen_private.api_keys(user_id,created_at desc);
create table if not exists qwen_private.usage (
  id uuid primary key,
  user_id uuid references qwen_private.profiles(user_id) on delete set null,
  ip_hash text not null references qwen_private.trials(ip_hash),
  environment text not null check (environment in ('sandbox','production')),
  source text not null check (source in ('web','api','mcp')),
  free_reserved int not null check (free_reserved between 0 and 6000),
  paid_reserved int not null check (paid_reserved >= 0),
  input_tokens int not null check (input_tokens >= 0),
  output_tokens int not null default 0 check (output_tokens >= 0),
  created_at timestamptz not null default now(),
  finished_at timestamptz
);
create index if not exists qwen_usage_owner on qwen_private.usage(user_id,created_at desc);
create table if not exists qwen_private.orders (
  id text primary key check (id ~ '^qw-[0-9a-f]{32}$'),
  user_id uuid not null references qwen_private.profiles(user_id) on delete restrict,
  environment text not null check (environment in ('sandbox','production')),
  request_id uuid not null,
  amount int not null default 10000 check(amount=10000),
  tokens int not null default 1000000 check(tokens=1000000),
  status text not null default 'creating' check (status in
      ('creating','pending','paid','failed','cancel','deny','expire','refund','partial_refund','chargeback','partial_chargeback')),
  checkout text,
  credited int not null default 0 check(credited between 0 and 1000000),
  transaction_id text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (environment,transaction_id),
  unique (user_id,environment,request_id)
);
create index if not exists qwen_orders_owner on qwen_private.orders(user_id,created_at desc);
create table if not exists qwen_private.role_events (
  id uuid primary key default gen_random_uuid(),
  actor uuid not null,
  target uuid not null,
  assigned text not null,
  created_at timestamptz not null default now()
);

alter table qwen_private.profiles enable row level security;
alter table qwen_private.wallets enable row level security;
alter table qwen_private.trials enable row level security;
alter table qwen_private.api_keys enable row level security;
alter table qwen_private.usage enable row level security;
alter table qwen_private.orders enable row level security;
alter table qwen_private.role_events enable row level security;
revoke all on all tables in schema qwen_private from public, anon, authenticated;

create or replace function public.qwen_version() returns jsonb
language sql security definer set search_path = '' as $$
  select jsonb_build_object('version',1);
$$;

-- Only the trusted API passes identities, after /auth/v1/user or key lookup.
create or replace function public.qwen_account(p_user uuid, p_ip text, p_env text)
returns jsonb language plpgsql security definer set search_path = '' as $$
declare
  email_address text;
  user_role text;
  paid bigint;
  trial int;
begin
  if p_user is not null then
    select u.email into email_address from auth.users u
    where u.id = p_user and u.email_confirmed_at is not null
      and (u.banned_until is null or u.banned_until <= now()) and u.deleted_at is null;
    if not found then return '{"error":"auth"}'; end if;
    insert into qwen_private.profiles(user_id) values(p_user) on conflict do nothing;
    select role into user_role from qwen_private.profiles where user_id=p_user;
    select balance into paid from qwen_private.wallets where user_id=p_user and environment=p_env;
  end if;
  select remaining into trial from qwen_private.trials where ip_hash=p_ip;
  return jsonb_build_object('user_id',p_user,'email',email_address,'role',coalesce(user_role,'guest'),
    'free',coalesce(trial,6000),'paid',greatest(coalesce(paid,0),0),'environment',p_env);
end;
$$;

create or replace function public.qwen_key_owner(p_digest text)
returns jsonb language plpgsql security definer set search_path = '' as $$
declare owner_id uuid;
begin
  update qwen_private.api_keys k set last_used_at=now()
  from auth.users u where k.digest=p_digest and k.revoked_at is null and u.id=k.user_id
    and u.email_confirmed_at is not null and u.deleted_at is null
    and (u.banned_until is null or u.banned_until <= now())
  returning k.user_id into owner_id;
  if not found then return '{"error":"auth"}'; end if;
  return jsonb_build_object('user_id',owner_id);
end;
$$;

create or replace function public.qwen_keys(
  p_user uuid, p_action text, p_name text default null, p_digest text default null,
  p_hint text default null, p_id uuid default null
) returns jsonb language plpgsql security definer set search_path = '' as $$
begin
  perform 1 from qwen_private.profiles where user_id=p_user for update;
  if not found then return '{"error":"auth"}'; end if;
  if p_action='create' then
    if (select count(*) from qwen_private.api_keys where user_id=p_user and revoked_at is null) >= 10
      then return '{"error":"key_limit"}'; end if;
    insert into qwen_private.api_keys(user_id,name,digest,hint)
      values (p_user,p_name,p_digest,p_hint);
  elsif p_action='revoke' then
    update qwen_private.api_keys set revoked_at=coalesce(revoked_at,now())
      where user_id=p_user and id=p_id;
    if not found then return '{"error":"missing"}'; end if;
  elsif p_action is distinct from 'list' then return '{"error":"invalid"}';
  end if;
  return jsonb_build_object('keys',coalesce((select jsonb_agg(t order by t.created_at desc)
    from (select id,name,hint,created_at,last_used_at from qwen_private.api_keys
    where user_id=p_user and revoked_at is null) t),'[]'::jsonb));
end;
$$;
-- Lock in the same order everywhere. Reserve input + at least one output
-- token, then use the IP grant before touching the account wallet.
create or replace function public.qwen_reserve(
  p_id uuid, p_user uuid, p_ip text, p_env text, p_input int, p_output int, p_source text
) returns jsonb language plpgsql security definer set search_path = '' as $$
declare
  trial int;
  paid bigint := 0;
  budget int;
  use_free int;
begin
  if p_input < 1 or p_output < 1 or p_input::bigint+p_output > 1048576
    then return '{"error":"invalid"}'; end if;
  insert into qwen_private.trials(ip_hash) values (p_ip) on conflict do nothing;
  select remaining into trial from qwen_private.trials where ip_hash=p_ip for update;
  if p_user is not null then
    insert into qwen_private.wallets(user_id,environment) values (p_user,p_env) on conflict do nothing;
    select greatest(balance,0) into paid from qwen_private.wallets
      where user_id=p_user and environment=p_env for update;
  end if;
  if trial+paid <= p_input then
    return jsonb_build_object('error','quota','available',trial+paid,'input',p_input);
  end if;
  budget := least(p_input+p_output,trial+paid);
  use_free := least(budget,trial);
  insert into qwen_private.usage(id,user_id,ip_hash,environment,source,free_reserved,paid_reserved,input_tokens)
    values (p_id,p_user,p_ip,p_env,p_source,use_free,budget-use_free,p_input);
  update qwen_private.trials set remaining=remaining-use_free where ip_hash=p_ip;
  if budget>use_free then
    update qwen_private.wallets set balance=balance-(budget-use_free)
      where user_id=p_user and environment=p_env;
  end if;
  return jsonb_build_object('output',budget-p_input);
end;
$$;

-- Idempotent settlement. Zero usage releases the complete hold on an upstream
-- failure. A partial response only consumes the recorded input and output.
create or replace function public.qwen_finish(p_id uuid,p_input int,p_output int)
returns jsonb language plpgsql security definer set search_path = '' as $$
declare
  hold qwen_private.usage;
  used int;
begin
  select * into hold from qwen_private.usage where id=p_id for update;
  if not found then return '{"error":"missing"}'; end if;
  if hold.finished_at is not null then return '{"settled":true}'; end if;
  if p_input<0 or p_output<0 or p_input::bigint+p_output > hold.free_reserved+hold.paid_reserved
    then return '{"error":"invalid"}'; end if;
  used := p_input+p_output;
  update qwen_private.trials set remaining=remaining+greatest(0,hold.free_reserved-used)
    where ip_hash=hold.ip_hash;
  if hold.paid_reserved>0 then
    update qwen_private.wallets set balance=balance+hold.paid_reserved-greatest(0,used-hold.free_reserved)
      where user_id=hold.user_id and environment=hold.environment;
  end if;
  update qwen_private.usage set input_tokens=p_input,output_tokens=p_output,finished_at=now()
    where id=p_id;
  return '{"settled":true}';
end;
$$;

-- The amount and token package come from database defaults, never a browser.
create or replace function public.qwen_order(
  p_user uuid,p_env text,p_action text,p_id text default null,
  p_request uuid default null,p_url text default null
) returns jsonb language plpgsql security definer set search_path = '' as $$
declare item qwen_private.orders;
begin
  if p_action='list' then
    return jsonb_build_object('orders',coalesce((select jsonb_agg(t order by t.created_at desc)
      from (select id,status,amount,tokens,credited,created_at,
        case when status='pending' then checkout end as checkout
        from qwen_private.orders where user_id=p_user and environment=p_env
        order by created_at desc limit 20) t),'[]'::jsonb));
  elsif p_action='create' then
    perform 1 from qwen_private.profiles where user_id=p_user for update;
    if not found then return '{"error":"auth"}'; end if;
    select * into item from qwen_private.orders
      where user_id=p_user and environment=p_env and request_id=p_request;
    if not found then
      if (select count(*) from qwen_private.orders where user_id=p_user and environment=p_env
           and created_at>now()-interval '10 minutes') >= 6 then return '{"error":"order_limit"}'; end if;
      insert into qwen_private.orders(id,user_id,environment,request_id)
        values (p_id,p_user,p_env,p_request) returning * into item;
    end if;
  elsif p_action='get' then
    select * into item from qwen_private.orders where id=p_id and user_id=p_user and environment=p_env;
  elsif p_action in ('attach','failed') then
    update qwen_private.orders set checkout=p_url,updated_at=now(),
      status=case when p_action='attach' then 'pending' else 'failed' end
    where id=p_id and user_id=p_user and environment=p_env and status='creating';
    select * into item from qwen_private.orders where id=p_id and user_id=p_user and environment=p_env;
  else return '{"error":"invalid"}';
  end if;
  if item.id is null then return '{"error":"missing"}'; end if;
  return jsonb_build_object('id',item.id,'amount',item.amount,'tokens',item.tokens,'status',item.status,
    'checkout',case when item.status='pending' then item.checkout end);
end;
$$;

-- Only called after verification against Midtrans Get Status, including for
-- replays, late/out-of-order webhooks and manual checks after downtime.
create or replace function public.qwen_payment(
  p_id text,p_env text,p_transaction text,p_amount int,p_status text,p_refund int
) returns jsonb language plpgsql security definer set search_path = '' as $$
declare
  item qwen_private.orders;
  credit int := 0;
  reversing boolean := p_status in ('refund','partial_refund','chargeback','partial_chargeback');
begin
  select * into item from qwen_private.orders where id=p_id and environment=p_env for update;
  if not found then return '{"error":"missing"}'; end if;
  if p_amount<>item.amount or p_refund not between 0 and item.amount
      or p_status not in ('pending','paid','expire','cancel','deny','refund','partial_refund','chargeback','partial_chargeback')
      or (item.transaction_id is not null and item.transaction_id<>p_transaction and item.credited>0)
    then return '{"error":"invalid"}'; end if;
  if p_status='paid' then credit:=item.tokens;
  elsif reversing then
    credit:=least(item.credited,(item.amount-p_refund)*100);
  end if;
  -- A delayed capture may not undo a refund. Failed attempts on a Snap
  -- link may precede a successful second attempt under the same order.
  if (item.status='paid' and not reversing and p_status<>'cancel')
     or (item.status in ('refund','partial_refund','chargeback','partial_chargeback') and not reversing)
     or (item.status='cancel' and item.transaction_id=p_transaction and p_status='paid')
     or (item.status in ('expire','cancel','deny') and p_status='pending') then
    return jsonb_build_object('status',item.status,'credited',item.credited);
  end if;
  if credit<>item.credited then
    insert into qwen_private.wallets(user_id,environment,balance)
      values(item.user_id,p_env,credit-item.credited)
      on conflict (user_id,environment) do update
        set balance=qwen_private.wallets.balance+excluded.balance;
  end if;
  update qwen_private.orders set status=p_status,credited=credit,transaction_id=p_transaction,
    updated_at=now() where id=p_id;
  return jsonb_build_object('status',p_status,'credited',credit);
end;
$$;

create or replace function public.qwen_admin(
  p_user uuid,p_env text,p_offset int default 0,p_target uuid default null,p_role text default null
) returns jsonb language plpgsql security definer set search_path = '' as $$
begin
  -- Serialize role changes before checking the actor's current privileges.
  if p_target is not null then
    perform pg_catalog.pg_advisory_xact_lock(187654,1);
  end if;
  if not exists(select 1 from qwen_private.profiles where user_id=p_user and role='admin')
    then return '{"error":"forbidden"}'; end if;
  if p_target is not null then
    if p_user=p_target or p_role is null or p_role not in ('admin','user')
      then return '{"error":"forbidden"}'; end if;
    update qwen_private.profiles set role=p_role where user_id=p_target;
    if not found then return '{"error":"missing"}'; end if;
    insert into qwen_private.role_events(actor,target,assigned) values (p_user,p_target,p_role);
  end if;
  return jsonb_build_object(
    'total',(select count(*) from qwen_private.profiles),
    'payments',(select count(*) from qwen_private.orders where environment=p_env and status='paid'),
    'users',coalesce((select jsonb_agg(t) from (
      select p.user_id,p.role,u.email,p.created_at,coalesce(w.balance,0) as balance
      from qwen_private.profiles p join auth.users u on u.id=p.user_id
      left join qwen_private.wallets w on w.user_id=p.user_id and w.environment=p_env
      order by p.created_at desc,p.user_id limit 20 offset greatest(0,p_offset)
    ) t),'[]'::jsonb));
end;
$$;

-- The SQL Editor owner remains the function owner. Only the backend service
-- role may execute these functions, even with Supabase's default API grants.
do $privileges$
declare fn regprocedure;
begin
  for fn in select p.oid::regprocedure from pg_proc p join pg_namespace n on n.oid=p.pronamespace
    where n.nspname='public' and p.proname in
      ('qwen_version','qwen_account','qwen_key_owner','qwen_keys','qwen_reserve',
       'qwen_finish','qwen_order','qwen_payment','qwen_admin')
  loop
    execute format('revoke all on function %s from public,anon,authenticated', fn);
    execute format('grant execute on function %s to service_role', fn);
  end loop;
end
$privileges$;
notify pgrst, 'reload schema';

-- FUNCTIONS
commit;
