from flask import Flask, render_template, request, redirect, session
import sqlite3
import pandas as pd
import numpy as np
import pickle
import os
import datetime
import math
import re   # ✅ for validation
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# ===== MODEL LOADING =====
MODEL_PATH = os.path.join("model", "car.pkl")
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print(f"✅ Model loaded successfully from {MODEL_PATH}")
else:
    model = None
    print(f"❌ Model file not found at {MODEL_PATH}. Please run train_model.py first.")

# ===== HELPER FUNCTIONS =====
def validate_username(username):
    """Allow only letters (no digits, no special chars)."""
    return re.match(r'^[A-Za-z]+$', username) is not None

def validate_password(password):
    """Password must have min 8 chars, uppercase, lowercase, number, special char."""
    return re.match(r'^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&]).{8,}$', password) is not None

# ===== ROUTES =====
@app.route('/')
@app.route('/first')
def first():
    return render_template('first.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        # ✅ Validation before checking DB
        if not validate_username(username):
            return render_template('login.html', error="❌ Username must contain only letters (A-Z, a-z).")
        if not validate_password(password):
            return render_template('login.html', error="❌ Invalid password format.")

        conn = sqlite3.connect('users.db')
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
        user = cursor.fetchone()
        conn.close()

        if user:
            session['user'] = user[4]
            session['role'] = user[6]
            return redirect('/admin' if session['role'] == 'admin' else '/index')
        else:
            return render_template('login.html', error="Invalid username or password")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    session.pop('role', None)
    return redirect('/login')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        fullname = request.form['fullname']
        email = request.form['email']
        phone = request.form['phone']
        username = request.form['username']
        password = request.form['password']
        confirm = request.form['confirm_password']
        role = 'user'

        # ===== VALIDATION =====
        

        # Username: only letters
        if not re.fullmatch("^[A-Za-z]+$", username):
            return render_template('register.html', error="Username should contain only letters (no numbers or special characters)")

        # Password: at least 8 chars, one uppercase, one lowercase, one digit, one special char
        if not re.fullmatch(r'^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&])[A-Za-z\d@$!%*?&]{8,}$', password):
            return render_template('register.html', error="Password must be at least 8 characters long, include uppercase, lowercase, number, and special character")

        # Confirm password check
        if password != confirm:
            return render_template('register.html', error="Passwords do not match")

        # ===== DB OPERATIONS =====
        conn = sqlite3.connect('users.db')
        cursor = conn.cursor()

        # Check if username already exists
        cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
        existing = cursor.fetchone()
        if existing:
            conn.close()
            return render_template('register.html', error="Username already exists")

        # Insert new user
        cursor.execute("INSERT INTO users (fullname, email, phone, username, password, role) VALUES (?, ?, ?, ?, ?, ?)",
                       (fullname, email, phone, username, password, role))
        conn.commit()
        conn.close()

        return redirect('/login')

    return render_template('register.html')


@app.route('/admin')
def admin_dashboard():
    if 'user' in session and session.get('role') == 'admin':
        conn = sqlite3.connect('users.db')
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users")
        users = cursor.fetchall()
        conn.close()
        return render_template('admin.html', users=users)
    return redirect('/login')

@app.route('/admin/delete/<int:user_id>')
def delete_user(user_id):
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    cursor.execute("DELETE FROM users WHERE id=?", (user_id,))
    conn.commit()
    conn.close()
    return redirect('/admin')

@app.route('/admin/edit/<int:user_id>', methods=['GET', 'POST'])
def edit_user(user_id):
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    if request.method == 'POST':
        fullname = request.form['fullname']
        email = request.form['email']
        phone = request.form['phone']
        username = request.form['username']
        password = request.form['password']

        # ✅ Apply same validation during edit
        if not validate_username(username):
            conn.close()
            return render_template('edit_user.html', user=(user_id, fullname, email, phone, username, password), 
                                   error="❌ Username must contain only letters.")
        if not validate_password(password):
            conn.close()
            return render_template('edit_user.html', user=(user_id, fullname, email, phone, username, password), 
                                   error="❌ Invalid password format.")

        cursor.execute("UPDATE users SET fullname=?, email=?, phone=?, username=?, password=? WHERE id=?",
                       (fullname, email, phone, username, password, user_id))
        conn.commit()
        conn.close()
        return redirect('/admin')
    cursor.execute("SELECT * FROM users WHERE id=?", (user_id,))
    user = cursor.fetchone()
    conn.close()
    return render_template('edit_user.html', user=user)

@app.route('/index')
def index():
    current_year = datetime.datetime.now().year
    return render_template('index.html', current_year=current_year)

@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/preview', methods=["POST"])
def preview():
    if request.method == 'POST':
        dataset = request.files['datasetfile']
        df = pd.read_csv(dataset, encoding='unicode_escape')
        df.set_index('Id', inplace=True)
        return render_template("preview.html", df_view=df)

@app.route("/predict", methods=['POST'])
def predict():
    if model is None:
        return render_template('index.html', prediction_text="❌ Model not found. Please train the model first.")
    try:
        current_year = datetime.datetime.now().year
        Year = int(request.form['Year'])
        Kms_Driven = int(request.form['Kms_Driven'])
        Owner = int(request.form['Owner'])

        if Year > current_year or Year < 1900:
            return render_template('index.html', prediction_text=f"❌ Invalid Year: {Year}.")

        Fuel_Type = request.form['Fuel_Type']
        fuel_type = 0 if Fuel_Type == 'Petrol' else 1
        Seller_Type = request.form['Seller_Type']
        seller_type = 0 if Seller_Type == 'Dealer' else 1
        Transmission = request.form['Transmission']
        transmission = 0 if Transmission == 'Automatic' else 1

        input_df = pd.DataFrame([{
            'year': Year,
            'kms_driven': Kms_Driven,
            'fuel_type': fuel_type,
            'seller_type': seller_type,
            'transmission': transmission,
            'owner': Owner
        }])

        prediction = model.predict(input_df)
        output = round(prediction[0], 2)

        return render_template('index.html', prediction_text=f"Predicted Price: ₹{output} Lakh")

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error processing input: {e}")

@app.route('/performance')
def performance():
    if model is None:
        return render_template('performance.html', error="Model not found. Train the model first.")
    df = pd.read_csv('model/car_data.csv')
    df.rename(columns={
        'Year': 'year',
        'Present_Price': 'present_price',
        'Kms_Driven': 'kms_driven',
        'Fuel_Type': 'fuel_type',
        'Seller_Type': 'seller_type',
        'Transmission': 'transmission',
        'Owner': 'owner',
        'Selling_Price': 'selling_price'
    }, inplace=True)

    df['fuel_type'] = df['fuel_type'].map({'Petrol': 0, 'Diesel': 1}).fillna(0).astype(int)
    df['seller_type'] = df['seller_type'].map({'Dealer': 0, 'Individual': 1}).fillna(0).astype(int)
    df['transmission'] = df['transmission'].map({'Manual': 0, 'Automatic': 1}).fillna(0).astype(int)

    X = df[['year', 'kms_driven', 'fuel_type', 'seller_type', 'transmission', 'owner']]
    y = df['selling_price']

    prediction = model.predict(X)

    r2 = round(r2_score(y, prediction), 2)
    mae = round(mean_absolute_error(y, prediction), 2)
    rmse = round(math.sqrt(mean_squared_error(y, prediction)), 2)
    std_dev = round(y.std() / y.mean() * 100, 2)

    plt.figure(figsize=(6, 4))
    plt.scatter(y, prediction, color='blue', label='Predicted vs Actual')
    plt.plot([min(y), max(y)], [min(y), max(y)], 'r--', label='Ideal Fit')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Actual vs Predicted Car Prices')
    plt.legend()

    plot_path = os.path.join('static', 'performance_plot.png')
    plt.savefig(plot_path)
    plt.close()

    return render_template(
        'performance.html',
        r2=r2,
        mae=mae,
        rmse=rmse,
        std_dev=std_dev,
        plot_image='performance_plot.png'
    )

if __name__ == "__main__":
    app.run(debug=True)
