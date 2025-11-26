import os
import psycopg2

dbname = os.getenv("dbname")
user = os.getenv("user")
password=os.getenv("password")
host=os.getenv("host")
port=os.getenv("port")

def connect_db():

    conn = psycopg2.connect(
    dbname=dbname,
    user=user,
    password=password,
    host=host,
    port=port
    
    )
    return conn