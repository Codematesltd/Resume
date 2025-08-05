create table profiles (
  id uuid references auth.users(id) primary key,
  name text not null,
  created_at timestamp with time zone default timezone('utc'::text, now())
);
