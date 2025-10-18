import sqlite3

# Connect to (or create) the database
conn = sqlite3.connect('users.db')
cursor = conn.cursor()

# Drop old table if exists (optional for clean reset)
cursor.execute("DROP TABLE IF EXISTS users")

# Create the new users table
cursor.execute('''
    CREATE TABLE users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fullname TEXT NOT NULL,
        email TEXT NOT NULL,
        phone TEXT NOT NULL,
        username TEXT NOT NULL UNIQUE,
        password TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'user'
    )
''')

# Insert a default admin user
cursor.execute('''
    INSERT INTO users (fullname, email, phone, username, password, role)
    VALUES (?, ?, ?, ?, ?, ?)
''', (
    'Admin User',
    'admin@example.com',
    '9999999999',
    'admin',
    'admin123',
    'admin'  # This value lets your login code recognize the admin
))

# Save and close
conn.commit()
conn.close()

print("Database and admin user initialized successfully.")
