create table if not exists images (
  id integer primary key autoincrement,
  original_name text not null,
  stored_name text not null unique,
  width integer not null,
  height integer not null,
  file_size integer not null,
  status text not null default 'new',
  created_at real not null,
  group_id integer references image_groups(id)
);

create table if not exists image_groups (
  id integer primary key autoincrement,
  name text not null unique,
  created_at real not null
);

create table if not exists vlm_results (
  id integer primary key autoincrement,
  image_id integer not null,
  provider text not null,
  has_crack integer not null,
  direction text not null,
  branching text not null,
  background_strength text not null,
  confidence real not null,
  reason text not null,
  recommended_strategy text not null,
  raw_json text not null,
  created_at real not null,
  foreign key(image_id) references images(id)
);

create table if not exists review_tasks (
  id integer primary key autoincrement,
  image_id integer not null unique,
  reason text not null,
  status text not null default 'pending',
  created_at real not null,
  updated_at real not null,
  foreign key(image_id) references images(id)
);

create table if not exists human_annotations (
  id integer primary key autoincrement,
  image_id integer not null unique,
  has_crack text not null,
  has_corrosion text not null default 'uncertain',
  direction text not null,
  branching text not null,
  background_strength text not null,
  image_quality text not null,
  note text not null default '',
  created_at real not null,
  updated_at real not null,
  foreign key(image_id) references images(id)
);

create table if not exists audit_logs (
  id integer primary key autoincrement,
  image_id integer,
  action text not null,
  detail text not null,
  created_at real not null
);
