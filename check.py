import sqlite3

conn = sqlite3.connect('users.db')
cursor = conn.cursor()

cursor.execute("SELECT * FROM users")
rows = cursor.fetchall()

if rows:
    for row in rows:
        print(row)
else:
    print("No users found.")

conn.close()
# This script connects to the SQLite database 'users.db' and retrieves all user records.