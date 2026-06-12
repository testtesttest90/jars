-- Airflow gets its own database inside the shared postgres instance.
CREATE DATABASE airflow;
GRANT ALL PRIVILEGES ON DATABASE airflow TO raguser;
