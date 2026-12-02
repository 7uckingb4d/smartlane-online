import psycopg2
import os
from loguru import logger


def main():
    postgres_user = os.getenv("POSTGRES_USER")
    postgres_password = os.getenv("POSTGRES_PASSWORD")
    postgres_db = os.getenv("POSTGRES_DB")
    postgres_host = os.getenv("POSTGRES_HOST")
    postgres_port = os.getenv("POSTGRES_PORT")
    conn_string = f"host='{postgres_host}' " \
                  f"dbname='{postgres_db}' " \
                  f"user='{postgres_user}' " \
                  f"password='{postgres_password}' " \
                  f"port={postgres_port}"
    try:
        logger.info("Connecting to database...")
        connection = psycopg2.connect(conn_string)
        logger.info(f"Successfully connected to {postgres_db}")
        logger.info(f"PostgreSQL database running on {postgres_host}:{postgres_port}")
        return connection
    except Exception as e:
        logger.error(f"Failed to connect to database: {e}")