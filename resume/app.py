from flask import Flask, request, render_template, jsonify, redirect, url_for, flash, session
import os
import sys
import joblib
import pandas as pd
from sentence_transformers import SentenceTransformer
from scripts.extract_text import extract_text_from_pdf
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from utils.llm_analyzer import LLMAnalyzer
from dotenv import load_dotenv
from supabase import create_client, Client
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('FLASK_SECRET_KEY', 'your-secret-key')

# Initialize Supabase client
supabase_url = os.getenv('SUPABASE_URL')
supabase_key = os.getenv('SUPABASE_KEY')
supabase: Client = create_client(supabase_url, supabase_key)

# Initialize models and encoders
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'models', 'xgboost_resume_model.pkl')
encoder_path = os.path.join(BASE_DIR, 'models', 'label_encoder.pkl')

# Authentication decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def train_model():
    """Train the model using the resume dataset"""
    print("Training new model...")
    
    # Load training data 
    data_path = os.path.join(BASE_DIR, 'data', 'resume_screening_data_500.csv')
    df = pd.read_csv(data_path)
    
    # Combine skills and keywords for better prediction
    df['combined_text'] = df['skills'] + ' ' + df['relevant_keywords']
    
    # Create embeddings
    embeddings = bert_model.encode(df['combined_text'].tolist(), show_progress_bar=True)
    
    # Prepare labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['job_applied_for'])
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(embeddings, y, test_size=0.2, random_state=42)
    model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
    model.fit(X_train, y_train)
    
    # Save both model and encoder
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(label_encoder, encoder_path)
    
    return model, label_encoder

# Initialize BERT model first
print("Initializing BERT model...")
bert_model = SentenceTransformer("all-MiniLM-L6-v2")

try:
    # Try to load the saved model and encoder
    print("Loading saved model and encoder...")
    model = joblib.load(model_path)
    label_encoder = joblib.load(encoder_path)
except FileNotFoundError:
    print("Model or encoder not found. Training new model...")
    model, label_encoder = train_model()

# Initialize LLM analyzer
llm_analyzer = LLMAnalyzer()

# Configure upload folder
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {'pdf'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    username = None
    if 'user_id' in session:
        res = supabase.from_('users').select('name').eq('id', session['user_id']).single().execute()
        username = res.data.get('name') if res.data else None
    return render_template('index.html', username=username)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        try:
            # fetch user record
            res = supabase.from_('users') \
                .select('id,password_hash') \
                .eq('email', email) \
                .single() \
                .execute()
            user = res.data
            if user and check_password_hash(user['password_hash'], password):
                session['user_id'] = user['id']
                return redirect(url_for('predict'))
            else:
                flash('Invalid email or password')
        except Exception as e:
            flash('Login error')
            print(f"Login error: {str(e)}")
    
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        # hash the password before storing
        password_hash = generate_password_hash(password)
        
        try:
            supabase.from_('users') \
                .insert([{"name": name, "email": email, "password_hash": password_hash}]) \
                .execute()
            return redirect(url_for('login'))
        except Exception as e:
            flash('Error creating account')
            print(f"Signup error: {str(e)}")
            return redirect(url_for('signup'))
    return render_template('signup.html')

@app.route('/logout')
def logout():
    try:
        session.pop('user_id', None)
    except Exception as e:
        print(f"Logout error: {str(e)}")
    return redirect(url_for('home'))

@app.route('/predict')
@login_required
def predict():
    username = None
    if 'user_id' in session:
        # fetch display name from users table
        res = supabase.from_('users') \
            .select('name') \
            .eq('id', session['user_id']) \
            .single() \
            .execute()
        username = res.data.get('name') if res.data else None

    return render_template('predict.html', username=username)

@app.route('/get-started')
def get_started():
    if 'user_id' in session:
        return redirect(url_for('predict'))
    else:
        flash('Please login to continue')
        return redirect(url_for('login'))

@app.route('/predict', methods=['POST'])
@login_required
def handle_predict():
    if 'resume' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['resume']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file format. Please upload a PDF file.'}), 400
    
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    try:
        file.save(filepath)
        
        # Extract text from PDF
        resume_text = extract_text_from_pdf(filepath)
        if not resume_text:
            return jsonify({'error': 'Could not extract text from PDF'}), 400
        
        # Get ML model predictions
        embedding = bert_model.encode([resume_text])
        prediction_encoded = model.predict(embedding)
        probabilities = model.predict_proba(embedding)[0]
        
        # Get LLM analysis
        llm_analysis = llm_analyzer.analyze_resume(resume_text)
        # Optionally parse LLM analysis for roles/skills if it's structured
        llm_roles_skills = llm_analysis.get("analysis", "")

        # Get top 3 roles with combined ML and LLM probabilities
        top_indices = np.argsort(probabilities)[-3:][::-1]
        top_predictions = []
        
        for idx in top_indices:
            role = label_encoder.inverse_transform([idx])[0]
            ml_prob = float(probabilities[idx] * 100)
            llm_prob = llm_analyzer.get_role_confidence(resume_text, role)

            # Combine ML and LLM probabilities (weighted average)
            combined_prob = (ml_prob * 0.6) + (llm_prob * 0.4)

            # Get LLM justification/explanation for this role
            try:
                llm_reason = llm_analyzer.explain_role_suggestion(resume_text, role)
            except Exception as e:
                llm_reason = f"No explanation available: {str(e)}"

            top_predictions.append({
                'role': role,
                'probability': combined_prob,
                'ml_confidence': ml_prob,
                'llm_confidence': llm_prob,
                'llm_reason': llm_reason
            })
        
        return jsonify({
            'success': True,
            'predictions': top_predictions,
            'llm_analysis': llm_analysis,
            'llm_roles_skills': llm_roles_skills,
            'text_preview': resume_text[:200] + "..."
        })
        
    except Exception as e:
        print(f"Error processing resume: {str(e)}")
        return jsonify({'error': str(e)}), 500
        
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)
    
    return jsonify({'error': 'Invalid file format'}), 400

@app.route('/about')
def about():
    username = None
    if 'user_id' in session:
        res = supabase.from_('users').select('name').eq('id', session['user_id']).single().execute()
        username = res.data.get('name') if res.data else None
    return render_template('about.html', username=username)

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    username = None
    if 'user_id' in session:
        res = supabase.from_('users').select('name').eq('id', session['user_id']).single().execute()
        username = res.data.get('name') if res.data else None

    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        message = request.form.get('message')
        try:
            supabase.from_('contact_messages').insert([{
                "name": name,
                "email": email,
                "message": message
            }]).execute()
            return jsonify({'success': True})
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)}), 500

    return render_template('contact.html', username=username, message_sent=False)

if __name__ == '__main__':
    app.run(debug=True)
