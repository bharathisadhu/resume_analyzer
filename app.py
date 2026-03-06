import os
import logging
import re
from typing import Dict, List, Any
from flask import Flask, render_template_string, request, redirect, url_for, flash, jsonify, session
from werkzeug.middleware.proxy_fix import ProxyFix
import uuid
import cv2
import numpy as np
from PIL import Image
import io
import PyPDF2
import docx
from datetime import datetime
import sqlite3

# ==================== DATABASE SETUP ====================
def init_db():
    """Initialize SQLite database"""
    conn = sqlite3.connect('resume_analyzer.db')
    c = conn.cursor()
    
    # Job Postings table
    c.execute('''CREATE TABLE IF NOT EXISTS job_postings (
        id TEXT PRIMARY KEY,
        job_title TEXT NOT NULL,
        description TEXT,
        positions INTEGER,
        manager_id TEXT,
        created_at TIMESTAMP,
        status TEXT DEFAULT 'active'
    )''')
    
    # Applications table
    c.execute('''CREATE TABLE IF NOT EXISTS applications (
        id TEXT PRIMARY KEY,
        job_id TEXT,
        candidate_email TEXT,
        resume_file TEXT,
        resume_score INTEGER,
        skills TEXT,
        experience REAL,
        applied_at TIMESTAMP,
        status TEXT DEFAULT 'pending',
        FOREIGN KEY(job_id) REFERENCES job_postings(id)
    )''')
    
    # Managers table for face encoding storage
    c.execute('''CREATE TABLE IF NOT EXISTS managers (
        id TEXT PRIMARY KEY,
        face_encoding BLOB,
        created_at TIMESTAMP
    )''')
    
    # Reference candidates table (from provided resume files)
    c.execute('''CREATE TABLE IF NOT EXISTS reference_candidates (
        id TEXT PRIMARY KEY,
        name TEXT,
        resume_score INTEGER,
        skills TEXT,
        experience REAL,
        source_file TEXT,
        created_at TIMESTAMP
    )''')
    
    # Job skills requirements table
    c.execute('''CREATE TABLE IF NOT EXISTS job_skills (
        id TEXT PRIMARY KEY,
        job_id TEXT,
        skill_name TEXT,
        importance TEXT DEFAULT 'medium',
        FOREIGN KEY(job_id) REFERENCES job_postings(id)
    )''')
    
    # Candidate hiring history table
    c.execute('''CREATE TABLE IF NOT EXISTS hiring_history (
        id TEXT PRIMARY KEY,
        candidate_id TEXT,
        job_id TEXT,
        match_score INTEGER,
        skill_score INTEGER,
        hired_at TIMESTAMP,
        status TEXT DEFAULT 'pending',
        FOREIGN KEY(candidate_id) REFERENCES reference_candidates(id),
        FOREIGN KEY(job_id) REFERENCES job_postings(id)
    )''')
    
    conn.commit()
    conn.close()

# ==================== RESUME ANALYZER CLASS ====================
class ResumeAnalyzer:
    def __init__(self):
        self.skills_database = {
            'programming_languages': [
                'python', 'java', 'javascript', 'c++', 'c#', 'c', 'php', 'ruby', 'go', 'rust',
                'swift', 'kotlin', 'scala', 'r', 'matlab', 'typescript', 'dart', 'perl', 'shell',
                'bash', 'powershell', 'sql', 'html', 'css', 'xml', 'json', 'yaml'
            ],
            'frameworks': [
                'react', 'angular', 'vue', 'node.js', 'express', 'django', 'flask', 'spring',
                'laravel', 'rails', 'asp.net', '.net', 'bootstrap', 'jquery', 'tensorflow',
                'pytorch', 'keras', 'scikit-learn', 'pandas', 'numpy', 'matplotlib', 'seaborn'
            ],
            'databases': [
                'mysql', 'postgresql', 'mongodb', 'redis', 'sqlite', 'oracle', 'sql server',
                'cassandra', 'dynamodb', 'elasticsearch', 'firebase', 'neo4j', 'mariadb'
            ],
            'cloud_platforms': [
                'aws', 'azure', 'gcp', 'google cloud', 'heroku', 'digitalocean', 'linode',
                'kubernetes', 'docker', 'jenkins', 'terraform', 'ansible', 'vagrant'
            ],
            'tools': [
                'git', 'github', 'gitlab', 'bitbucket', 'jira', 'confluence', 'slack', 'trello',
                'figma', 'sketch', 'photoshop', 'illustrator', 'postman', 'swagger', 'linux',
                'windows', 'macos', 'vim', 'vscode', 'intellij', 'eclipse', 'xcode'
            ],
            'ai_ml': [
                'machine learning', 'deep learning', 'neural networks', 'nlp', 'computer vision',
                'data science', 'artificial intelligence', 'big data', 'data mining', 'statistics',
                'predictive modeling', 'opencv', 'spacy', 'nltk', 'apache spark', 'hadoop'
            ]
        }
        
        self.companies_database = [
            'google', 'microsoft', 'apple', 'amazon', 'facebook', 'meta', 'netflix', 'tesla',
            'uber', 'airbnb', 'spotify', 'slack', 'zoom', 'salesforce', 'oracle', 'ibm',
            'intel', 'nvidia', 'adobe', 'twitter', 'linkedin', 'snapchat', 'dropbox',
            'palantir', 'stripe', 'square', 'coinbase', 'shopify', 'atlassian', 'github'
        ]

    def extract_text_from_pdf(self, file_path: str) -> str:
        try:
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                # Try to extract text from all pages
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                    except Exception as page_error:
                        logging.warning(f"Error on page {page_num}: {str(page_error)}")
                        continue
            
            if not text.strip():
                raise Exception("No text extracted from PDF")
            return text
        except Exception as e:
            logging.error(f"Error extracting text from PDF: {str(e)}")
            raise Exception("Failed to extract text from PDF file. Please ensure it's a valid PDF with readable text.")

    def extract_text_from_docx(self, file_path: str) -> str:
        try:
            doc = docx.Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            logging.error(f"Error extracting text from DOCX: {str(e)}")
            raise Exception("Failed to extract text from DOCX file")

    def extract_text(self, file_path: str) -> str:
        file_extension = file_path.lower().split('.')[-1]
        try:
            if file_extension == 'pdf':
                return self.extract_text_from_pdf(file_path)
            elif file_extension in ['docx', 'doc']:
                return self.extract_text_from_docx(file_path)
            else:
                raise Exception("Unsupported file format. Use PDF or DOCX files.")
        except Exception as e:
            logging.error(f"Text extraction failed: {str(e)}")
            raise e

    def extract_skills(self, text: str) -> Dict[str, List[str]]:
        text_lower = text.lower()
        found_skills = {}
        
        for category, skills in self.skills_database.items():
            found_skills[category] = []
            for skill in skills:
                pattern = r'\b' + re.escape(skill.lower()) + r'\b'
                if re.search(pattern, text_lower):
                    found_skills[category].append(skill.title())
        
        return found_skills

    def extract_experience_years(self, text: str) -> float:
        patterns = [
            r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*years?\s+(?:of\s+)?experience',
            r'experience.*?(\d+(?:\.\d+)?)\s*(?:\+)?\s*years?',
            r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*years?\s+in',
        ]
        
        years = []
        text_lower = text.lower()
        
        for pattern in patterns:
            matches = re.findall(pattern, text_lower)
            for match in matches:
                try:
                    years.append(float(match))
                except ValueError:
                    continue
        
        if years:
            return max(years)
        return 0

    def extract_companies(self, text: str) -> List[str]:
        found_companies = []
        text_lower = text.lower()
        
        for company in self.companies_database:
            if company.lower() in text_lower:
                found_companies.append(company.title())
        
        return list(set(found_companies))

    def identify_projects(self, text: str) -> Dict[str, List[str]]:
        projects = {'web': [], 'ai': [], 'database': [], 'cloud': [], 'mobile': []}
        text_lower = text.lower()
        
        project_indicators = {
            'web': ['website', 'web app', 'web application', 'frontend', 'backend', 'full stack'],
            'ai': ['machine learning', 'ai', 'artificial intelligence', 'neural network', 'deep learning'],
            'database': ['database', 'sql', 'mongodb', 'mysql', 'postgresql'],
            'cloud': ['cloud', 'aws', 'azure', 'gcp', 'docker', 'kubernetes'],
            'mobile': ['mobile', 'ios', 'android', 'react native', 'flutter']
        }
        
        for project_type, indicators in project_indicators.items():
            for indicator in indicators:
                if indicator in text_lower:
                    projects[project_type].append(indicator)
        
        return projects

    def calculate_resume_score(self, skills: Dict[str, List[str]], experience: float) -> int:
        score = 0
        total_skills = sum(len(skill_list) for skill_list in skills.values())
        skill_score = min(40, total_skills * 2)
        score += skill_score
        
        experience_score = min(30, experience * 2)
        score += experience_score
        
        return min(100, int(score))

    def analyze_resume(self, file_path: str) -> Dict[str, Any]:
        try:
            text = self.extract_text(file_path)
            
            if not text.strip():
                raise Exception("No text could be extracted from the resume")
            
            skills = self.extract_skills(text)
            experience = self.extract_experience_years(text)
            resume_score = self.calculate_resume_score(skills, experience)
            companies = self.extract_companies(text)
            projects = self.identify_projects(text)
            
            results = {
                'resume_score': resume_score,
                'experience_years': experience,
                'skills': skills,
                'companies': companies,
                'projects': projects,
                'total_skills': sum(len(skill_list) for skill_list in skills.values()),
            }
            
            logging.info(f"Resume analysis completed. Score: {resume_score}")
            return results
            
        except Exception as e:
            logging.error(f"Error in resume analysis: {str(e)}")
            raise e

# ==================== FACE RECOGNITION ====================
class FaceRecognitionHelper:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def get_face_encoding(self, image_path: str) -> np.ndarray:
        try:
            image = Image.open(image_path)
            image = np.array(image)
            if len(image.shape) == 2:
                gray = image
            else:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            if len(faces) == 0:
                return None
            
            x, y, w, h = faces[0]
            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (100, 100))
            
            hist = cv2.calcHist([face_resized], [0], None, [256], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            return hist
        except Exception as e:
            logging.error(f"Error extracting face: {str(e)}")
            return None
    
    def compare_faces(self, face1_encoding: np.ndarray, face2_encoding: np.ndarray) -> float:
        if face1_encoding is None or face2_encoding is None:
            return 0.0
        correlation = cv2.compareHist(face1_encoding, face2_encoding, cv2.HISTCMP_CORREL)
        return float(correlation)

# ==================== SKILL-BASED MATCHING ====================
def get_db():
    """Get database connection"""
    return sqlite3.connect('resume_analyzer.db')

def calculate_skill_match(candidate_skills: str, job_skills: List[str]) -> tuple:
    """Calculate skill-based matching score between candidate and job
    Returns: (overall_score, matching_skills, missing_skills)"""
    if not candidate_skills or not job_skills:
        return 0, [], job_skills
    
    candidate_skills_set = set(s.strip().lower() for s in candidate_skills.split(','))
    job_skills_set = set(s.strip().lower() for s in job_skills)
    
    matching = candidate_skills_set.intersection(job_skills_set)
    missing = job_skills_set - candidate_skills_set
    
    if len(job_skills_set) == 0:
        score = 100
    else:
        score = int((len(matching) / len(job_skills_set)) * 100)
    
    return score, list(matching), list(missing)

def extract_top_skills_from_candidates() -> Dict[str, int]:
    """Extract all unique skills from reference candidates and their frequency"""
    conn = get_db()
    candidates = conn.execute('SELECT skills FROM reference_candidates').fetchall()
    conn.close()
    
    skills_freq = {}
    for candidate in candidates:
        if candidate[0]:
            skills = [s.strip().lower() for s in candidate[0].split(',')]
            for skill in skills:
                skills_freq[skill] = skills_freq.get(skill, 0) + 1
    
    return dict(sorted(skills_freq.items(), key=lambda x: x[1], reverse=True))

def generate_dynamic_job_roles() -> List[Dict]:
    """Generate job roles dynamically based on actual candidate skills"""
    conn = get_db()
    candidates = conn.execute('SELECT skills FROM reference_candidates').fetchall()
    conn.close()
    
    # Extract all unique skills from candidates
    all_skills = set()
    for candidate in candidates:
        if candidate[0]:
            skills = [s.strip() for s in candidate[0].split(',') if s.strip()]
            all_skills.update(skills)
    
    # Group candidate skills into job roles
    all_skills = sorted(list(all_skills))
    
    # Map skills to potential job roles
    job_roles = []
    
    # Define skill-to-role mapping
    skill_to_roles = {
        'Python': 'Senior Python Developer',
        'Java': 'Java Backend Developer',
        'Javascript': 'Frontend Developer',
        'React': 'React Developer',
        'Angular': 'Angular Developer',
        'Vue': 'Vue.js Developer',
        'Node.js': 'Node.js Developer',
        'Django': 'Django Developer',
        'Flask': 'Flask Developer',
        'Express': 'Express.js Developer',
        'C++': 'C++ Developer',
        'C#': '.NET Developer',
        'PHP': 'PHP Developer',
        'Ruby': 'Ruby Developer',
        'Golang': 'Go Developer',
        'Rust': 'Rust Developer',
        'Swift': 'iOS Developer',
        'Kotlin': 'Android Developer',
        'Machine Learning': 'Machine Learning Engineer',
        'Deep Learning': 'Deep Learning Engineer',
        'Data Science': 'Data Scientist',
        'AWS': 'AWS Cloud Engineer',
        'Azure': 'Azure Cloud Engineer',
        'Docker': 'DevOps Engineer',
        'Kubernetes': 'Kubernetes Engineer',
        'Jenkins': 'CI/CD Engineer',
        'Terraform': 'Infrastructure Engineer',
        'SQL': 'Database Administrator',
        'MongoDB': 'NoSQL Database Engineer',
        'PostgreSQL': 'PostgreSQL DBA',
        'MySQL': 'MySQL DBA',
    }
    
    # Create roles for candidate skills
    role_set = set()
    for skill in all_skills:
        # Check if skill matches a known role
        for skill_key, role_name in skill_to_roles.items():
            if skill_key.lower() in skill.lower() or skill.lower() in skill_key.lower():
                role_set.add((role_name, skill))
                break
        else:
            # If no direct match, create a role based on the skill
            if 'machine' in skill.lower() and 'learning' in skill.lower():
                role_set.add(('Machine Learning Engineer', skill))
            elif 'data' in skill.lower():
                role_set.add(('Data Scientist', skill))
            elif 'cloud' in skill.lower() or 'aws' in skill.lower() or 'azure' in skill.lower():
                role_set.add(('Cloud Engineer', skill))
            elif 'frontend' in skill.lower() or 'react' in skill.lower() or 'vue' in skill.lower():
                role_set.add(('Frontend Developer', skill))
            elif 'backend' in skill.lower() or 'node' in skill.lower() or 'python' in skill.lower():
                role_set.add(('Backend Developer', skill))
            elif 'database' in skill.lower() or 'sql' in skill.lower():
                role_set.add(('Database Administrator', skill))
            elif 'devops' in skill.lower() or 'docker' in skill.lower():
                role_set.add(('DevOps Engineer', skill))
    
    # Aggregate roles and their skills
    role_skills_map = {}
    for role_name, skill in role_set:
        if role_name not in role_skills_map:
            role_skills_map[role_name] = []
        role_skills_map[role_name].append(skill)
    
    # Create role objects
    for role_name, skills_list in role_skills_map.items():
        job_roles.append({
            'name': role_name,
            'skills': skills_list
        })
    
    # Sort by number of required skills (descending)
    job_roles = sorted(job_roles, key=lambda x: len(x['skills']), reverse=True)
    
    return job_roles

# ==================== REFERENCE RESUMES LOADER ====================
def load_reference_resumes():
    """Load reference candidate resumes from provided paths"""
    reference_files = [
        r"c:\Users\bhara\OneDrive\resumes\SARAH CHEN.docx",
        r"c:\Users\bhara\OneDrive\resumes\ALEX JOHNSON.docx",
        r"c:\Users\bhara\OneDrive\resumes\DR. MICHAEL RODRIGUEZ.docx",
        r"c:\Users\bhara\OneDrive\resumes\EMMA THOMPSON.docx",
        r"c:\Users\bhara\OneDrive\resumes\JOHN SMITH.docx",
        r"c:\Users\bhara\OneDrive\resumes\k.pdf",
        r"c:\Users\bhara\OneDrive\resumes\RAHUL SHARMA.pdf",
        r"c:\Users\bhara\OneDrive\resumes\resume1.pdf",
    ]
    
    conn = sqlite3.connect('resume_analyzer.db')
    
    # Check if reference candidates already loaded
    existing = conn.execute('SELECT COUNT(*) FROM reference_candidates').fetchone()[0]
    
    if existing > 0:
        conn.close()
        return  # Already loaded
    
    analyzer = ResumeAnalyzer()
    
    for file_path in reference_files:
        if not os.path.exists(file_path):
            logging.warning(f"Reference resume not found: {file_path}")
            continue
        
        try:
            # Extract candidate name from filename
            file_name = os.path.basename(file_path)
            candidate_name = file_name.rsplit('.', 1)[0]  # Remove extension
            
            # Analyze resume
            analysis = analyzer.analyze_resume(file_path)
            
            # Extract skills as comma-separated string
            skills_str = ', '.join(
                [skill for skills_list in analysis['skills'].values() for skill in skills_list]
            )
            
            # Insert into database
            candidate_id = str(uuid.uuid4())
            conn.execute(
                '''INSERT INTO reference_candidates (id, name, resume_score, skills, experience, source_file, created_at) 
                   VALUES (?, ?, ?, ?, ?, ?, ?)''',
                (candidate_id, candidate_name, analysis['resume_score'], skills_str, 
                 analysis['experience_years'], file_name, datetime.now())
            )
            
            logging.info(f"Loaded reference resume: {candidate_name} (Score: {analysis['resume_score']})")
            
        except Exception as e:
            logging.error(f"Error loading reference resume {file_path}: {str(e)}")
    
    conn.commit()
    conn.close()

# ==================== TEMPLATES ====================
HOME_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Resume Analyzer</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
</head>
<body class="bg-light">
    <div class="container py-5">
        <div class="row justify-content-center">
            <div class="col-lg-6">
                <div class="card shadow-lg">
                    <div class="card-body p-5 text-center">
                        <i class="fas fa-file-alt fa-4x text-info mb-3"></i>
                        <h1 class="h2 fw-bold mb-4">Resume Analyzer</h1>
                        <p class="text-muted mb-4">Analyze resume & Get Hired</p>
                        
                        <div class="d-grid gap-3">
                            <a href="{{ url_for('candidate_login') }}" class="btn btn-success btn-lg">
                                <i class="fas fa-user"></i> Candidate Login
                            </a>
                            <a href="{{ url_for('manager_login') }}" class="btn btn-info btn-lg">
                                <i class="fas fa-user-tie"></i> Manager Login
                            </a>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''

CANDIDATE_LOGIN_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Candidate Login</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body class="bg-light">
    <div class="container py-5">
        <div class="row justify-content-center">
            <div class="col-lg-5">
                <div class="card shadow-lg">
                    <div class="card-body p-5">
                        <h3 class="text-center mb-4"><i class="fas fa-user"></i> Candidate Login</h3>
                        
                        {% with messages = get_flashed_messages(with_categories=true) %}
                            {% if messages %}
                                {% for category, message in messages %}
                                    <div class="alert alert-{{ 'danger' if category == 'error' else 'success' }}">
                                        {{ message }}
                                    </div>
                                {% endfor %}
                            {% endif %}
                        {% endwith %}

                        <form method="POST" action="{{ url_for('candidate_login') }}">
                            <div class="mb-3">
                                <label for="email" class="form-label">Email Address</label>
                                <input type="email" class="form-control" id="email" name="email" required>
                            </div>
                            <div class="d-grid">
                                <button type="submit" class="btn btn-success btn-lg">Login</button>
                            </div>
                        </form>
                        <div class="text-center mt-3">
                            <a href="{{ url_for('home') }}" class="btn btn-link">Back to Home</a>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''

CANDIDATE_DASHBOARD_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Candidate Dashboard</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
</head>
<body>
    <nav class="navbar navbar-dark bg-success">
        <div class="container-fluid">
            <span class="navbar-brand mb-0 h1"><i class="fas fa-user"></i> Candidate Dashboard</span>
            <div class="ms-auto">
                <span class="text-white me-3">{{ email }}</span>
                <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm">Logout</a>
            </div>
        </div>
    </nav>

    <div class="container py-5">
        {% with messages = get_flashed_messages(with_categories=true) %}
            {% if messages %}
                {% for category, message in messages %}
                    <div class="alert alert-{{ 'danger' if category == 'error' else 'success' }}">
                        {{ message }}
                    </div>
                {% endfor %}
            {% endif %}
        {% endwith %}

        <h2 class="mb-4">Upload & Analyze Your Resume</h2>
        
        <div class="card shadow">
            <div class="card-body">
                <form method="POST" action="{{ url_for('upload_resume') }}" enctype="multipart/form-data">
                    <div class="mb-3">
                        <label for="resume" class="form-label">Select Resume (PDF/DOCX)</label>
                        <input type="file" class="form-control" id="resume" name="resume" accept=".pdf,.docx,.doc" required>
                    </div>
                    <button type="submit" class="btn btn-primary btn-lg">
                        <i class="fas fa-chart-line"></i> Analyze Resume
                    </button>
                </form>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''

RESULTS_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Resume Analysis Results</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
</head>
<body>
    <nav class="navbar navbar-dark bg-success">
        <div class="container-fluid">
            <span class="navbar-brand mb-0 h1">Resume Analysis Results</span>
            <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm">Logout</a>
        </div>
    </nav>

    <div class="container py-4">
        <div class="row mb-4">
            <div class="col-md-3">
                <div class="card text-center">
                    <div class="card-body">
                        <h3 class="text-info">{{ results.resume_score }}/100</h3>
                        <p class="mb-0">Resume Score</p>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card text-center">
                    <div class="card-body">
                        <h3>{{ "%.1f"|format(results.experience_years) }}</h3>
                        <p class="mb-0">Years Experience</p>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card text-center">
                    <div class="card-body">
                        <h3>{{ results.total_skills }}</h3>
                        <p class="mb-0">Skills Found</p>
                    </div>
                </div>
            </div>
        </div>

        <div class="row">
            <div class="col-lg-8">
                <div class="card">
                    <div class="card-header"><h5>Skills Identified</h5></div>
                    <div class="card-body">
                        {% for category, skills in results.skills.items() %}
                            {% if skills %}
                                <h6 class="text-info">{{ category.replace('_', ' ').title() }}</h6>
                                <div class="mb-3">
                                    {% for skill in skills %}
                                        <span class="badge bg-secondary me-1 mb-1">{{ skill }}</span>
                                    {% endfor %}
                                </div>
                            {% endif %}
                        {% endfor %}
                    </div>
                </div>
            </div>
        </div>

        <div class="text-center mt-4">
            <a href="{{ url_for('candidate_dashboard') }}" class="btn btn-primary">Analyze Another Resume</a>
            <a href="{{ url_for('logout') }}" class="btn btn-secondary">Logout</a>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''

MANAGER_LOGIN_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Manager Face Recognition</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <style>
        #video { 
            background: #000; 
            width: 100%; 
            border-radius: 10px;
            display: block;
        }
        .camera-container {
            position: relative;
            background: #f0f0f0;
            border-radius: 10px;
            overflow: hidden;
            margin: 20px 0;
        }
        .status-alert {
            font-size: 16px;
            padding: 10px;
            margin: 10px 0;
        }
        .nav-tabs .nav-link {
            color: #666;
        }
        .nav-tabs .nav-link.active {
            color: #0d6efd;
            border-bottom: 3px solid #0d6efd;
        }
    </style>
</head>
<body class="bg-light">
    <div class="container py-5">
        <div class="row justify-content-center">
            <div class="col-lg-6">
                <div class="card shadow-lg">
                    <div class="card-body p-5">
                        <h3 class="text-center mb-2"><i class="fas fa-face-smile text-info"></i> Manager Login</h3>
                        <p class="text-muted text-center mb-4">Face recognition authentication</p>
                        
                        {% with messages = get_flashed_messages(with_categories=true) %}
                            {% if messages %}
                                {% for category, message in messages %}
                                    <div class="alert alert-{{ 'danger' if category == 'error' else 'success' }}">
                                        {{ message }}
                                    </div>
                                {% endfor %}
                            {% endif %}
                        {% endwith %}

                        <!-- Tab Navigation -->
                        <ul class="nav nav-tabs mb-4" role="tablist">
                            <li class="nav-item" role="presentation">
                                <button class="nav-link active" id="camera-tab" data-bs-toggle="tab" data-bs-target="#camera-panel" type="button">
                                    <i class="fas fa-camera"></i> Camera
                                </button>
                            </li>
                            <li class="nav-item" role="presentation">
                                <button class="nav-link" id="upload-tab" data-bs-toggle="tab" data-bs-target="#upload-panel" type="button">
                                    <i class="fas fa-upload"></i> Upload Photo
                                </button>
                            </li>
                        </ul>

                        <!-- Tab Content -->
                        <div class="tab-content">
                            <!-- Camera Tab -->
                            <div class="tab-pane fade show active" id="camera-panel" role="tabpanel">
                                <div id="cameraError" class="alert alert-warning d-none" role="alert">
                                    <i class="fas fa-exclamation-triangle"></i> <strong>Camera Not Available</strong>
                                    <p class="mb-0 mt-2">Your browser doesn't support live camera access. Please use the "Upload Photo" tab instead with a selfie image.</p>
                                </div>

                                <div id="cameraContainer" style="display:none;">
                                    <div class="camera-container">
                                        <video id="video" width="400" height="300" autoplay muted playsinline></video>
                                        <canvas id="canvas" width="400" height="300" style="display:none;"></canvas>
                                    </div>
                                    
                                    <div id="statusContainer">
                                        <div class="status-alert alert alert-info" role="alert">
                                            <div id="status">
                                                <i class="fas fa-spinner fa-spin"></i> Requesting camera access...
                                            </div>
                                        </div>
                                    </div>
                                    
                                    <form id="faceForm" method="POST" action="{{ url_for('verify_face') }}" enctype="multipart/form-data" style="display:none;">
                                        <input type="hidden" name="image" id="imageInput">
                                        <button type="submit" class="btn btn-success btn-lg w-100">
                                            <i class="fas fa-check-circle"></i> Verify & Login
                                        </button>
                                    </form>
                                    
                                    <div id="captureButtons">
                                        <button type="button" class="btn btn-primary btn-lg w-100 mb-2" onclick="captureImage()" id="captureBtn" disabled>
                                            <i class="fas fa-camera"></i> Capture Photo
                                        </button>
                                        <button type="button" class="btn btn-outline-secondary btn-sm" onclick="retryCamera()" id="retryBtn" style="display:none;">
                                            <i class="fas fa-redo"></i> Try Again
                                        </button>
                                    </div>
                                </div>
                            </div>

                            <!-- Upload Tab -->
                            <div class="tab-pane fade" id="upload-panel" role="tabpanel">
                                <p class="text-muted mb-3">Upload a clear face photo (JPG, PNG, or similar):</p>
                                <form method="POST" action="{{ url_for('verify_face_upload') }}" enctype="multipart/form-data">
                                    <div class="mb-3">
                                        <input type="file" class="form-control" id="faceImage" name="faceImage" accept="image/*" required>
                                        <small class="form-text text-muted">Tip: Take a clear selfie photo from your device</small>
                                    </div>
                                    <button type="submit" class="btn btn-success btn-lg w-100">
                                        <i class="fas fa-upload"></i> Upload & Login
                                    </button>
                                </form>
                            </div>
                        </div>

                        <div class="text-center mt-4">
                            <a href="{{ url_for('home') }}" class="btn btn-link">Back to Home</a>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        let stream = null;
        let cameraInitialized = false;
        let cameraSupported = false;

        function checkCameraSupport() {
            cameraSupported = !!(navigator && navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
            
            if (!cameraSupported) {
                console.warn("Camera not supported");
                document.getElementById('cameraError').classList.remove('d-none');
                document.getElementById('cameraContainer').style.display = 'none';
                document.getElementById('upload-tab').click();
            } else {
                document.getElementById('cameraContainer').style.display = 'block';
                initWebcam();
            }
        }
        
        async function initWebcam() {
            if (!cameraSupported) return;
            
            try {
                console.log("Attempting to access camera...");
                
                const constraints = {
                    audio: false,
                    video: {
                        facingMode: 'user',
                        width: { ideal: 400 },
                        height: { ideal: 300 }
                    }
                };
                
                stream = await navigator.mediaDevices.getUserMedia(constraints);
                
                const videoElement = document.getElementById('video');
                videoElement.srcObject = stream;
                
                videoElement.onloadedmetadata = function() {
                    videoElement.play();
                    document.getElementById('status').innerHTML = '✓ Camera ready! Position your face clearly and click "Capture Photo".';
                    document.getElementById('statusContainer').classList.remove('alert-info');
                    document.getElementById('statusContainer').classList.add('alert-success');
                    document.getElementById('captureBtn').disabled = false;
                    cameraInitialized = true;
                    console.log("Camera successfully initialized");
                };
                
            } catch (error) {
                console.error("Camera error:", error);
                handleCameraError(error);
            }
        }
        
        function handleCameraError(error) {
            const statusDiv = document.getElementById('status');
            const captureBtn = document.getElementById('captureBtn');
            const retryBtn = document.getElementById('retryBtn');
            
            captureBtn.disabled = true;
            retryBtn.style.display = 'inline-block';
            
            if (error.name === 'NotAllowedError') {
                statusDiv.innerHTML = '<i class="fas fa-ban"></i> Camera permission denied. Please allow camera access or use the "Upload Photo" tab.';
            } else if (error.name === 'NotFoundError' || error.name === 'DevicesNotFoundError') {
                statusDiv.innerHTML = '<i class="fas fa-exclamation-triangle"></i> No camera found. Please use "Upload Photo" tab with a selfie.';
            } else if (error.name === 'NotReadableError' || error.name === 'SecurityError') {
                statusDiv.innerHTML = '<i class="fas fa-lock-open"></i> Camera blocked or in use. Try "Upload Photo" tab instead.';
            } else {
                statusDiv.innerHTML = '<i class="fas fa-exclamation-circle"></i> Camera error: ' + error.message;
            }
            
            document.getElementById('statusContainer').classList.add('alert-danger');
            document.getElementById('statusContainer').classList.remove('alert-info', 'alert-success');
        }
        
        function captureImage() {
            if (!cameraInitialized) {
                alert('Camera not ready yet. Please wait...');
                return;
            }
            
            const video = document.getElementById('video');
            const canvas = document.getElementById('canvas');
            
            if (!video || !canvas) {
                alert('Camera element not found');
                return;
            }
            
            try {
                const ctx = canvas.getContext('2d');
                ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
                
                canvas.toBlob(function(blob) {
                    if (!blob) {
                        alert('Failed to capture image');
                        return;
                    }
                    
                    const file = new File([blob], "face.png", {type: "image/png"});
                    const dataTransfer = new DataTransfer();
                    dataTransfer.items.add(file);
                    
                    document.getElementById('imageInput').files = dataTransfer.files;
                    
                    document.getElementById('status').innerHTML = '✓ Photo captured! Click "Verify & Login" to proceed.';
                    document.getElementById('statusContainer').classList.remove('alert-info', 'alert-danger');
                    document.getElementById('statusContainer').classList.add('alert-success');
                    
                    document.getElementById('captureButtons').style.display = 'none';
                    document.getElementById('faceForm').style.display = 'block';
                    
                    console.log("Image captured successfully");
                }, 'image/png');
                
            } catch (error) {
                console.error("Capture error:", error);
                alert('Error capturing image: ' + error.message);
            }
        }
        
        function retryCamera() {
            if (stream) {
                stream.getTracks().forEach(track => track.stop());
            }
            
            document.getElementById('status').innerHTML = '<i class="fas fa-spinner fa-spin"></i> Requesting camera access...';
            document.getElementById('statusContainer').classList.add('alert-info');
            document.getElementById('statusContainer').classList.remove('alert-danger', 'alert-success');
            document.getElementById('captureBtn').disabled = true;
            document.getElementById('retryBtn').style.display = 'none';
            document.getElementById('captureButtons').style.display = 'block';
            document.getElementById('faceForm').style.display = 'none';
            cameraInitialized = false;
            
            setTimeout(initWebcam, 500);
        }
        
        window.addEventListener('load', function() {
            console.log("Page loaded - checking camera support");
            setTimeout(checkCameraSupport, 500);
        });
        
        window.addEventListener('beforeunload', function() {
            if (stream) {
                stream.getTracks().forEach(track => track.stop());
            }
        });
    </script>
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''

MANAGER_DASHBOARD_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Manager Dashboard</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
</head>
<body>
    <nav class="navbar navbar-dark bg-info">
        <div class="container-fluid">
            <span class="navbar-brand mb-0 h1"><i class="fas fa-briefcase"></i> Manager Dashboard</span>
            <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm">Logout</a>
        </div>
    </nav>

    <div class="container-fluid py-4">
        {% with messages = get_flashed_messages(with_categories=true) %}
            {% if messages %}
                {% for category, message in messages %}
                    <div class="alert alert-{{ 'danger' if category == 'error' else 'success' if category == 'success' else 'info' }} alert-dismissible fade show">
                        {{ message }}
                        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                    </div>
                {% endfor %}
            {% endif %}
        {% endwith %}

        <div class="row mb-4">
            <div class="col-md-6">
                <h2><i class="fas fa-tasks"></i> Hiring Positions</h2>
                <p class="text-muted">Select a job role to analyze and hire candidates</p>
            </div>
            <div class="col-md-6 text-end">
                <a href="{{ url_for('view_all_candidates') }}" class="btn btn-primary btn-lg me-2">
                    <i class="fas fa-users"></i> View All Candidates
                </a>
                <a href="{{ url_for('hired_employees') }}" class="btn btn-success btn-lg">
                    <i class="fas fa-trophy"></i> View Hired Employees
                </a>
            </div>
        </div>

        {% if jobs %}
            <div class="row">
                {% for job in jobs %}
                    <div class="col-md-6 col-lg-4 mb-4">
                        <div class="card h-100 shadow-sm hover-shadow" style="cursor: pointer; transition: all 0.3s ease;" 
                             onmouseover="this.style.transform='translateY(-5px)'; this.style.boxShadow='0 8px 16px rgba(0,0,0,0.15)';"
                             onmouseout="this.style.transform='translateY(0)'; this.style.boxShadow='';">
                            <div class="card-header bg-gradient text-white" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
                                <h5 class="mb-0">{{ job[1] }}</h5>
                            </div>
                            <div class="card-body">
                                <p class="text-muted mb-2">
                                    <i class="fas fa-align-left"></i> Description
                                </p>
                                <p class="mb-3">{{ job[2][:120] if job[2] else 'No description provided' }}...</p>
                                
                                <div class="mb-3">
                                    <small class="text-muted">
                                        <i class="fas fa-calendar"></i> Posted: {{ job[5] }}
                                    </small>
                                </div>

                                <a href="{{ url_for('view_candidates', job_id=job[0]) }}" class="btn btn-info btn-block w-100">
                                    <i class="fas fa-search"></i> Analyze Candidates
                                </a>
                            </div>
                        </div>
                    </div>
                {% endfor %}
            </div>
        {% else %}
            <div class="alert alert-info" role="alert">
                <i class="fas fa-info-circle"></i> No job positions available. Please create positions first.
            </div>
        {% endif %}

        <div class="mt-5 pt-4 border-top">
            <h4 class="mb-3">Resources</h4>
            <div class="row">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-body">
                            <h6 class="card-title"><i class="fas fa-users"></i> Reference Candidates</h6>
                            <p class="text-muted">View benchmark candidates from reference resumes</p>
                            <a href="{{ url_for('hired_employees') }}" class="btn btn-sm btn-outline-primary">View Hired</a>
                        </div>
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-body">
                            <h6 class="card-title"><i class="fas fa-chart-line"></i> Analytics</h6>
                            <p class="text-muted">View hiring statistics and candidate metrics</p>
                            <button class="btn btn-sm btn-outline-primary" disabled>Coming Soon</button>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''

CANDIDATES_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Job Candidates Analysis</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <style>
        .score-badge {
            font-size: 24px;
            font-weight: bold;
            padding: 10px 15px;
            border-radius: 8px;
        }
        .score-excellent { background-color: #28a745; color: white; }
        .score-good { background-color: #17a2b8; color: white; }
        .score-fair { background-color: #ffc107; color: black; }
        .score-poor { background-color: #dc3545; color: white; }
        .candidate-rank {
            position: absolute;
            top: 10px;
            right: 10px;
            background: #0d6efd;
            color: white;
            padding: 5px 12px;
            border-radius: 20px;
            font-weight: bold;
        }
        .skill-badge {
            display: inline-block;
            margin: 3px;
        }
    </style>
</head>
<body>
    <nav class="navbar navbar-dark bg-info">
        <div class="container-fluid">
            <span class="navbar-brand mb-0 h1">
                <i class="fas fa-briefcase"></i> {{ job_title }} - Candidate Analysis
            </span>
            <div>
                <a href="{{ url_for('manager_dashboard') }}" class="btn btn-outline-light btn-sm">
                    <i class="fas fa-arrow-left"></i> Back
                </a>
                <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm">
                    <i class="fas fa-sign-out-alt"></i> Logout
                </a>
            </div>
        </div>
    </nav>

    <div class="container-fluid py-4">
        {% with messages = get_flashed_messages(with_categories=true) %}
            {% if messages %}
                {% for category, message in messages %}
                    <div class="alert alert-{{ 'danger' if category == 'error' else 'success' if category == 'success' else 'info' }} alert-dismissible fade show">
                        {{ message }}
                        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                    </div>
                {% endfor %}
            {% endif %}
        {% endwith %}

        <div class="row mb-4">
            <div class="col-md-6">
                <h3><i class="fas fa-users"></i> Available Candidates</h3>
            </div>
            <div class="col-md-6 text-end">
                <span class="badge bg-secondary">{{ applications|length }} candidate(s)</span>
            </div>
        </div>

        {% if applications %}
            <div class="row">
                {% for app in applications %}
                    <div class="col-lg-6 mb-4">
                        <div class="card h-100 shadow-sm" style="position: relative;">
                            <!-- Rank Badge -->
                            <div class="candidate-rank">
                                #{{ loop.index }} / {{ applications|length }}
                            </div>
                            
                            <!-- Score Header -->
                            <div class="card-header" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white;">
                                <div class="d-flex justify-content-between align-items-center">
                                    <div>
                                        <h6 class="mb-0">{{ app[2] }}</h6>
                                        <small>Applied: {{ app[7] }}</small>
                                    </div>
                                    <div class="text-end">
                                        {% if app[4] >= 80 %}
                                            <div class="score-badge score-excellent">{{ app[4] }}</div>
                                            <small class="text-white"><i class="fas fa-star"></i> Excellent</small>
                                        {% elif app[4] >= 60 %}
                                            <div class="score-badge score-good">{{ app[4] }}</div>
                                            <small class="text-white"><i class="fas fa-thumbs-up"></i> Good</small>
                                        {% elif app[4] >= 40 %}
                                            <div class="score-badge score-fair">{{ app[4] }}</div>
                                            <small><i class="fas fa-info-circle"></i> Fair</small>
                                        {% else %}
                                            <div class="score-badge score-poor">{{ app[4] }}</div>
                                            <small class="text-white"><i class="fas fa-exclamation-triangle"></i> Low</small>
                                        {% endif %}
                                    </div>
                                </div>
                            </div>

                            <div class="card-body">
                                <!-- Experience -->
                                <div class="mb-3">
                                    <strong><i class="fas fa-briefcase"></i> Experience</strong>
                                    <p class="mb-0">{{ "%.1f"|format(app[6]) }} years in the field</p>
                                </div>

                                <!-- Score Breakdown -->
                                <div class="mb-3">
                                    <strong><i class="fas fa-chart-pie"></i> Score Breakdown</strong>
                                    <div class="mt-2">
                                        <div class="d-flex justify-content-between mb-1">
                                            <small>Overall Match</small>
                                            <small>{{ app[4] }}%</small>
                                        </div>
                                        <div class="progress" style="height: 8px;">
                                            <div class="progress-bar" role="progressbar" style="width: {{ app[4] }}%;" aria-valuenow="{{ app[4] }}" aria-valuemin="0" aria-valuemax="100"></div>
                                        </div>
                                    </div>
                                </div>

                                <!-- Skills -->
                                <div class="mb-3">
                                    <strong><i class="fas fa-tags"></i> Key Skills</strong>
                                    <div class="mt-2">
                                        {% if app[5] %}
                                            {% set skills = app[5].split(',') %}
                                            {% for skill in skills[:6] %}
                                                <span class="badge bg-secondary skill-badge">{{ skill.strip() }}</span>
                                            {% endfor %}
                                            {% if skills|length > 6 %}
                                                <span class="badge bg-light text-dark skill-badge">+{{ skills|length - 6 }} more</span>
                                            {% endif %}
                                        {% else %}
                                            <span class="text-muted">No skills found</span>
                                        {% endif %}
                                    </div>
                                </div>

                                <!-- Status -->
                                <div class="mb-3">
                                    <strong>Status:</strong>
                                    {% if app[8] == 'pending' %}
                                        <span class="badge bg-warning text-dark"><i class="fas fa-hourglass-half"></i> Under Review</span>
                                    {% elif app[8] == 'accepted' %}
                                        <span class="badge bg-success"><i class="fas fa-check-circle"></i> Accepted</span>
                                    {% elif app[8] == 'rejected' %}
                                        <span class="badge bg-danger"><i class="fas fa-times-circle"></i> Rejected</span>
                                    {% endif %}
                                </div>
                            </div>

                            <!-- Action Buttons -->
                            <div class="card-footer bg-light">
                                <div class="btn-group w-100" role="group">
                                    {% if app[8] != 'accepted' %}
                                        <form method="POST" action="{{ url_for('accept_candidate', app_id=app[0]) }}" style="width: 48%;">
                                            <button type="submit" class="btn btn-success w-100">
                                                <i class="fas fa-check-circle"></i> Hire
                                            </button>
                                        </form>
                                    {% else %}
                                        <button class="btn btn-success w-48" disabled>
                                            <i class="fas fa-check-circle"></i> Hired
                                        </button>
                                    {% endif %}
                                    
                                    {% if app[8] != 'rejected' %}
                                        <form method="POST" action="{{ url_for('reject_candidate', app_id=app[0]) }}" style="width: 48%; margin-left: 4%;">
                                            <button type="submit" class="btn btn-danger w-100">
                                                <i class="fas fa-times-circle"></i> Reject
                                            </button>
                                        </form>
                                    {% else %}
                                        <button class="btn btn-danger w-48" disabled style="margin-left: 4%;">
                                            <i class="fas fa-times-circle"></i> Rejected
                                        </button>
                                    {% endif %}
                                </div>
                            </div>
                        </div>
                    </div>
                {% endfor %}
            </div>

            <!-- Summary Section -->
            <div class="row mt-4">
                <div class="col-12">
                    <div class="card bg-light">
                        <div class="card-header bg-info text-white">
                            <h5 class="mb-0"><i class="fas fa-chart-bar"></i> Summary</h5>
                        </div>
                        <div class="card-body">
                            <div class="row text-center">
                                <div class="col-md-3">
                                    <h6>Total Candidates</h6>
                                    <h3 class="text-info">{{ applications|length }}</h3>
                                </div>
                                <div class="col-md-3">
                                    <h6>Top Score</h6>
                                    <h3 class="text-success">{{ applications[0][4] if applications else 0 }}/100</h3>
                                </div>
                                <div class="col-md-3">
                                    <h6>Avg. Score</h6>
                                    <h3 class="text-warning">{{ (applications|map(attribute=4)|sum / applications|length)|int if applications else 0 }}/100</h3>
                                </div>
                                <div class="col-md-3">
                                    <h6>Average Experience</h6>
                                    <h3 class="text-primary">{{ "%.1f"|format(applications|map(attribute=6)|sum / applications|length) if applications else 0 }} yrs</h3>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        {% else %}
            <div class="alert alert-info" role="alert">
                <i class="fas fa-info-circle"></i> No candidates have applied for this position yet.
            </div>
        {% endif %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''

HIRED_EMPLOYEES_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Hired Employees</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
</head>
<body>
    <nav class="navbar navbar-dark bg-success">
        <div class="container-fluid">
            <span class="navbar-brand mb-0 h1"><i class="fas fa-users"></i> Hired Employees</span>
            <div>
                <a href="{{ url_for('manager_dashboard') }}" class="btn btn-outline-light btn-sm">Back</a>
                <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm">Logout</a>
            </div>
        </div>
    </nav>

    <div class="container py-4">
        {% if hired %}
            <table class="table table-striped">
                <thead>
                            <tr>
                                <th>Employee Name</th>
                                <th>Score</th>
                                <th>Experience</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for emp in hired %}
                            <tr>
                                <td>{{ emp[1] }}</td>
                                <td><span class="badge bg-success">{{ emp[2] }}/100</span></td>
                                <td>{{ "%.1f"|format(emp[4] if emp[4] is not none else 0) }} years</td>
                            </tr>
                            {% endfor %}
                        </tbody>
            </table>
        {% else %}
            <div class="alert alert-info">No hired employees yet.</div>
        {% endif %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''

# ==================== ALL CANDIDATES TEMPLATE ====================
ALL_CANDIDATES_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>View All Candidates</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <style>
        .score-badge {
            font-size: 20px;
            font-weight: bold;
            padding: 8px 12px;
            border-radius: 8px;
        }
        .score-excellent { background-color: #28a745; color: white; }
        .score-good { background-color: #17a2b8; color: white; }
        .score-fair { background-color: #ffc107; color: black; }
        .score-poor { background-color: #dc3545; color: white; }
        .skill-filter-btn {
            margin: 5px;
        }
        .candidate-hidden {
            opacity: 0.5;
            pointer-events: none;
        }
    </style>
</head>
<body>
    <nav class="navbar navbar-dark" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
        <div class="container-fluid">
            <span class="navbar-brand mb-0 h1"><i class="fas fa-users"></i> View All Candidates</span>
            <div>
                <a href="{{ url_for('manager_dashboard') }}" class="btn btn-outline-light btn-sm">
                    <i class="fas fa-arrow-left"></i> Back to Dashboard
                </a>
                <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm">Logout</a>
            </div>
        </div>
    </nav>

    <div class="container-fluid py-4">
        <!-- Skill Filter Section -->
        <div class="card mb-4 shadow-sm">
            <div class="card-header bg-info text-white">
                <h5 class="mb-0"><i class="fas fa-filter"></i> Filter by Candidate Skills</h5>
            </div>
            <div class="card-body">
                {% if skills_freq %}
                    <div id="skill-filters" class="mb-3">
                        <small class="text-muted d-block mb-2"><strong>Click any skill to filter candidates who have it:</strong></small>
                        {% for skill, freq in skills_freq.items() %}
                            <button class="btn btn-outline-primary skill-filter-btn btn-sm" data-skill="{{ skill }}" onclick="toggleSkillFilter('{{ skill }}')">
                                {{ skill.title() }} <span class="badge bg-secondary">{{ freq }}</span>
                            </button>
                        {% endfor %}
                    </div>
                    <button class="btn btn-warning btn-sm" onclick="clearFilters()">Clear All Filters</button>
                {% else %}
                    <div class="alert alert-info mb-0">
                        <i class="fas fa-info-circle"></i> No skills found in candidate resumes
                    </div>
                {% endif %}
            </div>
        </div>

        <!-- Candidates Display -->
        <div class="row">
            {% for cand in candidates %}
                <div class="col-lg-6 col-xl-4 mb-4" id="candidate-{{ cand[0] }}" data-candidate-skills="{{ (cand[3] or '')|lower|replace(', ', ',') }}">
                    <div class="card h-100 shadow-sm hover-card" style="transition: all 0.3s ease;">
                        <div class="card-header" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white;">
                            <div class="d-flex justify-content-between align-items-center">
                                <div>
                                    <h6 class="mb-0">{{ cand[1] }}</h6>
                                    <small><i class="fas fa-file"></i> {{ cand[5] }}</small>
                                </div>
                                <div class="text-end">
                                    {% if cand[2] >= 80 %}
                                        <div class="score-badge score-excellent">{{ cand[2] }}</div>
                                    {% elif cand[2] >= 60 %}
                                        <div class="score-badge score-good">{{ cand[2] }}</div>
                                    {% elif cand[2] >= 40 %}
                                        <div class="score-badge score-fair">{{ cand[2] }}</div>
                                    {% else %}
                                        <div class="score-badge score-poor">{{ cand[2] }}</div>
                                    {% endif %}
                                </div>
                            </div>
                        </div>

                        <div class="card-body">
                            <!-- Experience -->
                            <div class="mb-3">
                                <strong><i class="fas fa-briefcase"></i> Experience</strong>
                                <p class="mb-0">{{ "%.1f"|format(cand[4]) }} years</p>
                            </div>

                            <!-- Skills -->
                            <div class="mb-3">
                                <strong><i class="fas fa-tags"></i> Skills</strong>
                                <div class="mt-2">
                                    {% if cand[3] %}
                                        {% set skills = cand[3].split(',') %}
                                        {% for skill in skills %}
                                            <span class="badge bg-secondary me-1 mb-2">{{ skill.strip() if skill else '' }}</span>
                                        {% endfor %}
                                    {% else %}
                                        <span class="text-muted">No skills found</span>
                                    {% endif %}
                                </div>
                            </div>

                            <!-- Job Role Matches -->
                            <div class="mb-3">
                                <strong><i class="fas fa-graduation-cap"></i> Best Job Matches</strong>
                                <div class="mt-2">
                                    {% set matches = job_matches.get(cand[0], []) %}
                                    {% if matches %}
                                        {% for match in matches[:3] %}
                                            <div class="mb-2">
                                                <div class="d-flex justify-content-between">
                                                    <small>{{ match[0] }}</small>
                                                    <small class="badge bg-success">{{ match[1] }}% match</small>
                                                </div>
                                                <div class="progress" style="height: 6px;">
                                                    <div class="progress-bar bg-success" style="width: {{ match[1] }}%"></div>
                                                </div>
                                            </div>
                                        {% endfor %}
                                    {% else %}
                                        <span class="text-muted">No suitable roles</span>
                                    {% endif %}
                                </div>
                            </div>
                        </div>

                        <!-- Action Buttons -->
                        <div class="card-footer bg-light">
                            <a href="{{ url_for('candidate_details', candidate_id=cand[0]) }}" class="btn btn-info btn-sm w-100">
                                <i class="fas fa-search"></i> View Details & Hire
                            </a>
                        </div>
                    </div>
                </div>
            {% endfor %}
        </div>

        {% if not candidates %}
            <div class="alert alert-info">
                <i class="fas fa-info-circle"></i> No candidates found. Please upload candidate resumes first.
            </div>
        {% endif %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        let activeFilters = [];

        function toggleSkillFilter(skill) {
            const skillLower = (skill || '').toLowerCase();
            const idx = activeFilters.indexOf(skillLower);
            if (idx > -1) {
                activeFilters.splice(idx, 1);
            } else {
                activeFilters.push(skillLower);
            }
            filterCandidates();
            updateFilterButtons();
        }

        function filterCandidates() {
            const candidates = document.querySelectorAll('[id^="candidate-"]');
            candidates.forEach(card => {
                try {
                    const skillsData = card.getAttribute('data-candidate-skills') || '';
                    const skillsLower = skillsData.split(',').map(s => s.trim()).filter(Boolean).map(s => s.toLowerCase());

                    let show = activeFilters.length === 0;
                    if (activeFilters.length > 0) {
                        show = activeFilters.some(filter => skillsLower.includes(filter));
                    }
                    card.style.display = show ? '' : 'none';
                } catch (e) {
                    console.error('Error filtering candidate:', e);
                    card.style.display = '';
                }
            });
        }

        function updateFilterButtons() {
            const buttons = document.querySelectorAll('.skill-filter-btn');
            buttons.forEach(btn => {
                const skillKey = (btn.dataset.skill || '').toLowerCase();
                const isActive = activeFilters.includes(skillKey);

                if (isActive) {
                    btn.classList.remove('btn-outline-primary');
                    btn.classList.add('btn-primary');
                } else {
                    btn.classList.remove('btn-primary');
                    btn.classList.add('btn-outline-primary');
                }
            });
        }

        function clearFilters() {
            activeFilters = [];
            filterCandidates();
            updateFilterButtons();
        }
    </script>
</body>
</html>'''

# ==================== CANDIDATE DETAILS TEMPLATE ====================
CANDIDATE_DETAILS_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Candidate Details - Hiring Options</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <style>
        .score-badge {
            font-size: 32px;
            font-weight: bold;
            padding: 15px;
            border-radius: 8px;
            display: inline-block;
        }
        .score-excellent { background-color: #28a745; color: white; }
        .score-good { background-color: #17a2b8; color: white; }
        .score-fair { background-color: #ffc107; color: black; }
        .score-poor { background-color: #dc3545; color: white; }
        .role-match-card {
            border-left: 4px solid #0d6efd;
            cursor: pointer;
            transition: all 0.3s ease;
        }
        .role-match-card:hover {
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
            border-left-color: #28a745;
        }
        .role-match-card.selected {
            background-color: #e7f3ff;
            border-left-color: #28a745;
        }
    </style>
</head>
<body>
    <nav class="navbar navbar-dark" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
        <div class="container-fluid">
            <span class="navbar-brand mb-0 h1"><i class="fas fa-user-check"></i> Candidate Details</span>
            <div>
                <a href="{{ url_for('view_all_candidates') }}" class="btn btn-outline-light btn-sm">
                    <i class="fas fa-arrow-left"></i> Back to Candidates
                </a>
                <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm">Logout</a>
            </div>
        </div>
    </nav>

    <div class="container-fluid py-4">
        {% with messages = get_flashed_messages(with_categories=true) %}
            {% if messages %}
                {% for category, message in messages %}
                    <div class="alert alert-{{ 'danger' if category == 'error' else 'success' if category == 'success' else 'info' }} alert-dismissible fade show">
                        {{ message }}
                        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                    </div>
                {% endfor %}
            {% endif %}
        {% endwith %}

        <div class="row mb-4">
            <div class="col-lg-8">
                <div class="card shadow">
                    <div class="card-header" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white;">
                        <h4 class="mb-0">{{ candidate[1] }}</h4>
                    </div>
                    <div class="card-body">
                        <div class="row mb-4">
                            <div class="col-md-6">
                                <h6><i class="fas fa-briefcase"></i> Experience</h6>
                                <h3 class="text-primary">{{ "%.1f"|format(candidate[4]) }} years</h3>
                            </div>
                            <div class="col-md-6 text-end">
                                <h6>Overall Score</h6>
                                {% if candidate[2] >= 80 %}
                                    <div class="score-badge score-excellent">{{ candidate[2] }}</div>
                                {% elif candidate[2] >= 60 %}
                                    <div class="score-badge score-good">{{ candidate[2] }}</div>
                                {% elif candidate[2] >= 40 %}
                                    <div class="score-badge score-fair">{{ candidate[2] }}</div>
                                {% else %}
                                    <div class="score-badge score-poor">{{ candidate[2] }}</div>
                                {% endif %}
                            </div>
                        </div>

                        <h6 class="mb-3"><i class="fas fa-tags"></i> All Skills</h6>
                        <div class="mb-4">
                            {% if candidate[3] %}
                                {% set skills = candidate[3].split(',') %}
                                {% for skill in skills %}
                                    <span class="badge bg-secondary me-1 mb-2">{{ skill.strip() }}</span>
                                {% endfor %}
                            {% else %}
                                <span class="text-muted">No skills found</span>
                            {% endif %}
                        </div>

                        <p class="text-muted"><small><i class="fas fa-file"></i> Source: {{ candidate[5] }}</small></p>
                    </div>
                </div>
            </div>

            <div class="col-lg-4">
                <div class="card shadow">
                    <div class="card-header bg-success text-white">
                        <h6 class="mb-0"><i class="fas fa-briefcase"></i> Available Job Roles</h6>
                    </div>
                    <div class="card-body" style="max-height: 600px; overflow-y: auto;">
                        {% if not available_roles %}
                            <p class="text-muted">No jobs available at this time.</p>
                        {% endif %}
                        
                        {% for role in available_roles %}
                            <div class="role-match-card p-3 mb-3" onclick="selectRole('{{ role.name }}', this)">
                                <div class="d-flex justify-content-between align-items-start mb-2">
                                    <strong class="text-primary">{{ role.name }}</strong>
                                    <span class="badge bg-info">{{ role.match_score }}% match</span>
                                </div>
                                
                                <div class="progress mb-2" style="height: 6px;">
                                    <div class="progress-bar bg-success" style="width: {{ role.match_score }}%"></div>
                                </div>
                                
                                <div style="font-size: 12px;">
                                    <strong class="text-success">{{ role.matching_skills|length }}/{{ role.required_skills|length }} skills match</strong>
                                </div>
                                
                                <div class="mt-2" style="font-size: 11px;">
                                    {% if role.matching_skills %}
                                        <span class="badge bg-success">{{ role.matching_skills|join(', ') }}</span>
                                    {% endif %}
                                </div>
                                
                                {% if role.missing_skills %}
                                    <div class="mt-2" style="font-size: 11px;">
                                        <small class="text-muted">Missing: {{ role.missing_skills|join(', ') }}</small>
                                    </div>
                                {% endif %}
                            </div>
                        {% endfor %}
                    </div>
                </div>
            </div>
        </div>

        <!-- Hiring Action Section -->
        <div class="row">
            <div class="col-lg-12">
                <div class="card shadow">
                    <div class="card-header bg-primary text-white">
                        <h6 class="mb-0"><i class="fas fa-check-circle"></i> Take Action</h6>
                    </div>
                    <div class="card-body">
                        <form method="POST" action="{{ url_for('hire_candidate_for_role', candidate_id=candidate[0]) }}">
                            <div class="row">
                                <div class="col-md-8">
                                    <label for="selected-role" class="form-label"><strong>Select Role to Hire For:</strong></label>
                                    <select id="selected-role" name="role_name" class="form-select" required>
                                        <option value="">-- Select a job role --</option>
                                        {% for role in available_roles %}
                                            <option value="{{ role.name }}">
                                                {{ role.name }} ({{ role.match_score }}% match)
                                            </option>
                                        {% endfor %}
                                    </select>
                                </div>
                                <div class="col-md-4 d-flex align-items-end gap-2">
                                    <button type="submit" class="btn btn-success w-100">
                                        <i class="fas fa-check-circle"></i> Hire for Selected Role
                                    </button>
                                </div>
                            </div>
                        </form>

                        <div class="row mt-3">
                            <div class="col-md-12">
                                <button class="btn btn-light" onclick="goBack()" style="width: 100%;">
                                    <i class="fas fa-times"></i> Cancel
                                </button>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        function selectRole(roleName, element) {
            // Remove previous selection
            document.querySelectorAll('.role-match-card').forEach(card => {
                card.classList.remove('selected');
            });
            // Add selection to clicked element
            element.classList.add('selected');
            // Update select
            document.getElementById('selected-role').value = roleName;
        }
        
        function goBack() {
            window.location.href = '{{ url_for("view_all_candidates") }}';
        }
    </script>
</body>
</html>'''

# ==================== FLASK APP ====================
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
app.secret_key = "resume-analyzer-secret-key"
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {'pdf', 'docx', 'doc'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

init_db()
analyzer = ResumeAnalyzer()
face_helper = FaceRecognitionHelper()

# Load reference resumes from provided files
try:
    load_reference_resumes()
    logging.info("Reference resumes loaded successfully")
except Exception as e:
    logging.warning(f"Could not load reference resumes: {str(e)}")

# Sample jobs
JOBS = [
    (1, 'Senior Python Developer', 'Looking for experienced Python developer with 5+ years', 2, 'manager1', '2026-02-21'),
    (2, 'Full Stack Developer', 'React + Node.js developer needed', 1, 'manager1', '2026-02-20'),
    (3, 'Data Scientist', 'ML and AI specialist required', 3, 'manager1', '2026-02-19')
]

ALLOWED_EMAILS = [
    'bharathisadhu139@gmail.com',
    '23091a0526@rgmcet.edu.in',
    '23091a0508@rgmcet.edu.in',
    'aravetiakshithalaxmi1@gmail.com'
]

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_db():
    conn = sqlite3.connect('resume_analyzer.db')
    conn.row_factory = sqlite3.Row
    return conn

# ==================== ROUTES ====================
@app.route('/')
def home():
    return render_template_string(HOME_TEMPLATE)

@app.route('/candidate/login', methods=['GET', 'POST'])
def candidate_login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        if email in ALLOWED_EMAILS:
            session['role'] = 'candidate'
            session['email'] = email
            flash(f'Welcome {email}!', 'success')
            return redirect(url_for('candidate_dashboard'))
        else:
            flash('Email not authorized. Contact admin.', 'error')
    return render_template_string(CANDIDATE_LOGIN_TEMPLATE)

@app.route('/candidate/dashboard')
def candidate_dashboard():
    if session.get('role') != 'candidate':
        return redirect(url_for('home'))
    return render_template_string(CANDIDATE_DASHBOARD_TEMPLATE, email=session.get('email'))

@app.route('/upload_resume', methods=['POST'])
def upload_resume():
    if session.get('role') != 'candidate':
        return redirect(url_for('home'))
    
    if 'resume' not in request.files:
        flash('No file selected', 'error')
        return redirect(url_for('candidate_dashboard'))
    
    file = request.files['resume']
    if not file or not allowed_file(file.filename):
        flash('Invalid file type. Please upload PDF or DOCX files only.', 'error')
        return redirect(url_for('candidate_dashboard'))
    
    try:
        # Get file extension
        ext = file.filename.rsplit('.', 1)[1].lower()
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], str(uuid.uuid4()) + '.' + ext)
        file.save(filepath)
        
        flash('Processing your resume...', 'info')
        results = analyzer.analyze_resume(filepath)
        
        # Save analysis to database
        conn = get_db()
        app_id = str(uuid.uuid4())
        skills_str = ', '.join([s for skills_list in results['skills'].values() for s in skills_list])
        
        conn.execute(
            'INSERT INTO applications (id, job_id, candidate_email, resume_file, resume_score, skills, experience, applied_at, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (app_id, None, session.get('email'), file.filename, results['resume_score'], skills_str, results['experience_years'], datetime.now(), 'analyzed')
        )
        conn.commit()
        conn.close()
        
        # Clean up
        if os.path.exists(filepath):
            os.remove(filepath)
        
        return render_template_string(RESULTS_TEMPLATE, results=results)
    
    except Exception as e:
        logging.error(f"Resume upload error: {str(e)}")
        flash(f'Error processing resume: {str(e)}', 'error')
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except:
                pass
        return redirect(url_for('candidate_dashboard'))

@app.route('/manager/login')
def manager_login():
    return render_template_string(MANAGER_LOGIN_TEMPLATE)

@app.route('/verify_face', methods=['POST'])
def verify_face():
    if 'image' not in request.files:
        flash('No image provided', 'error')
        return redirect(url_for('manager_login'))
    
    file = request.files['image']
    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_face.png')
    
    try:
        file.save(temp_path)
        
        # Get face encoding from uploaded image
        captured_encoding = face_helper.get_face_encoding(temp_path)
        
        if captured_encoding is None:
            flash('No face detected. Please try again with clear face.', 'error')
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return redirect(url_for('manager_login'))
        
        # Get manager encoding from database
        conn = get_db()
        manager_record = conn.execute('SELECT * FROM managers WHERE id = ?', ('default_manager',)).fetchone()
        conn.close()
        
        if manager_record is None:
            # First time login - register this face
            conn = get_db()
            conn.execute(
                'INSERT INTO managers (id, face_encoding, created_at) VALUES (?, ?, ?)',
                ('default_manager', captured_encoding.tobytes(), datetime.now())
            )
            conn.commit()
            conn.close()
            
            session['role'] = 'manager'
            session['manager_id'] = 'manager1'
            flash('✓ Face registered! Welcome Manager', 'success')
            logging.info("Manager face registered for first time")
        else:
            # Verify against existing face
            stored_encoding = np.frombuffer(manager_record[1], dtype=np.float32)
            similarity = face_helper.compare_faces(captured_encoding, stored_encoding)
            
            logging.info(f"Face similarity score: {similarity:.2%}")
            
            if similarity >= 0.5:  # 50% match threshold
                session['role'] = 'manager'
                session['manager_id'] = 'manager1'
                flash(f'✓ Face verified! Welcome Manager (Match: {similarity:.0%})', 'success')
            else:
                flash(f'✗ Face not recognized (Match: {similarity:.0%}). Please try again.', 'error')
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                return redirect(url_for('manager_login'))
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return redirect(url_for('manager_dashboard'))
    
    except Exception as e:
        logging.error(f"Face verification error: {str(e)}")
        flash(f'Error during face verification: {str(e)}', 'error')
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
    
    return redirect(url_for('manager_login'))

@app.route('/verify_face_upload', methods=['POST'])
def verify_face_upload():
    """Handle face verification via file upload"""
    if 'faceImage' not in request.files:
        flash('No image provided', 'error')
        return redirect(url_for('manager_login'))
    
    file = request.files['faceImage']
    if not file or file.filename == '':
        flash('No image selected', 'error')
        return redirect(url_for('manager_login'))
    
    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_upload_face.png')
    
    try:
        file.save(temp_path)
        
        # Get face encoding from uploaded image
        captured_encoding = face_helper.get_face_encoding(temp_path)
        
        if captured_encoding is None:
            flash('No face detected in image. Please upload a clear face photo.', 'error')
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return redirect(url_for('manager_login'))
        
        # Get manager encoding from database
        conn = get_db()
        manager_record = conn.execute('SELECT * FROM managers WHERE id = ?', ('default_manager',)).fetchone()
        conn.close()
        
        if manager_record is None:
            # First time login - register this face
            conn = get_db()
            conn.execute(
                'INSERT INTO managers (id, face_encoding, created_at) VALUES (?, ?, ?)',
                ('default_manager', captured_encoding.tobytes(), datetime.now())
            )
            conn.commit()
            conn.close()
            
            session['role'] = 'manager'
            session['manager_id'] = 'manager1'
            flash('✓ Face registered! Welcome Manager', 'success')
            logging.info("Manager face registered via file upload")
        else:
            # Verify against existing face
            stored_encoding = np.frombuffer(manager_record[1], dtype=np.float32)
            similarity = face_helper.compare_faces(captured_encoding, stored_encoding)
            
            logging.info(f"Face similarity score (upload): {similarity:.2%}")
            
            if similarity >= 0.5:  # 50% match threshold
                session['role'] = 'manager'
                session['manager_id'] = 'manager1'
                flash(f'✓ Face verified! Welcome Manager (Match: {similarity:.0%})', 'success')
            else:
                flash(f'✗ Face not recognized (Match: {similarity:.0%}). Please try again.', 'error')
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                return redirect(url_for('manager_login'))
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return redirect(url_for('manager_dashboard'))
    
    except Exception as e:
        logging.error(f"Face upload verification error: {str(e)}")
        flash(f'Error processing face image: {str(e)}', 'error')
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
    
    return redirect(url_for('manager_login'))

@app.route('/manager/dashboard')
def manager_dashboard():
    if session.get('role') != 'manager':
        return redirect(url_for('home'))
    
    return render_template_string(MANAGER_DASHBOARD_TEMPLATE, jobs=JOBS)

@app.route('/reference_candidates')
def reference_candidates():
    """View all reference candidates for comparison"""
    if session.get('role') != 'manager':
        return redirect(url_for('home'))
    
    conn = get_db()
    ref_candidates = conn.execute('SELECT * FROM reference_candidates ORDER BY resume_score DESC').fetchall()
    conn.close()
    
    return render_template_string(
        '''<!DOCTYPE html>
        <html>
        <head>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
            <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
        </head>
        <body>
            <nav class="navbar navbar-dark bg-info">
                <div class="container-fluid">
                    <span class="navbar-brand mb-0 h1"><i class="fas fa-users"></i> Reference Candidates</span>
                    <div>
                        <a href="{{ url_for('manager_dashboard') }}" class="btn btn-outline-light btn-sm">Back to Dashboard</a>
                        <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm ms-2">Logout</a>
                    </div>
                </div>
            </nav>
            <div class="container py-4">
                <h3 class="mb-4">Benchmark Candidates (Loaded from Reference Resume Files)</h3>
                <p class="text-muted">Use these as benchmarks to compare with your applicants</p>
                
                {% if candidates %}
                    <div class="row">
                        {% for cand in candidates %}
                            <div class="col-lg-6 mb-4">
                                <div class="card">
                                    <div class="card-header">
                                        <div class="d-flex justify-content-between">
                                            <h6 class="mb-0">{{ cand[1] }}</h6>
                                            <span class="badge bg-success">{{ cand[2] }}/100</span>
                                        </div>
                                    </div>
                                    <div class="card-body">
                                        <p><strong>Experience:</strong> {{ "%.1f"|format(cand[4]) }} years</p>
                                        <p><strong>Skills:</strong></p>
                                        <div>
                                            {% if cand[3] %}
                                                {% set skills = cand[3].split(',') %}
                                                {% for skill in skills[:6] %}
                                                    <span class="badge bg-secondary me-1 mb-1">{{ skill.strip() }}</span>
                                                {% endfor %}
                                                {% if skills|length > 6 %}
                                                    <span class="badge bg-light text-dark">+{{ skills|length - 6 }} more</span>
                                                {% endif %}
                                            {% endif %}
                                        </div>
                                        <div class="progress mt-3">
                                            <div class="progress-bar bg-success" style="width: {{ cand[2] }}%"></div>
                                        </div>
                                        <small class="text-muted mt-2 d-block">Source: {{ cand[5] }}</small>
                                    </div>
                                </div>
                            </div>
                        {% endfor %}
                    </div>
                {% else %}
                    <div class="alert alert-info">No reference candidates loaded yet.</div>
                {% endif %}
            </div>
            <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
        </body>
        </html>''',
        candidates=ref_candidates
    )

@app.route('/candidates/<job_id>')
def view_candidates(job_id):
    if session.get('role') != 'manager':
        return redirect(url_for('home'))
    
    job = next((j for j in JOBS if j[0] == int(job_id)), None)
    if not job:
        flash('Job not found', 'error')
        return redirect(url_for('manager_dashboard'))
    
    conn = get_db()
    applications = conn.execute(
        'SELECT * FROM applications WHERE job_id = ? ORDER BY resume_score DESC',
        (job_id,)
    ).fetchall()
    conn.close()
    
    return render_template_string(CANDIDATES_TEMPLATE, applications=applications, job_title=job[1])

@app.route('/accept_candidate/<app_id>', methods=['POST'])
def accept_candidate(app_id):
    if session.get('role') != 'manager':
        return redirect(url_for('home'))
    
    conn = get_db()
    conn.execute('UPDATE applications SET status = ? WHERE id = ?', ('accepted', app_id))
    conn.commit()
    conn.close()
    
    flash('Candidate accepted!', 'success')
    return redirect(url_for('manager_dashboard'))

@app.route('/reject_candidate/<app_id>', methods=['POST'])
def reject_candidate(app_id):
    if session.get('role') != 'manager':
        return redirect(url_for('home'))
    
    conn = get_db()
    conn.execute('UPDATE applications SET status = ? WHERE id = ?', ('rejected', app_id))
    conn.commit()
    conn.close()
    
    flash('Candidate rejected', 'success')
    return redirect(url_for('manager_dashboard'))

@app.route('/hired_employees')
def hired_employees():
    if session.get('role') != 'manager':
        return redirect(url_for('home'))
    
    # Get both applications (old system) and reference candidates (new system)
    conn = get_db()
    
    # Applications from the old candidate submission system
    hired_apps = conn.execute(
        'SELECT id, candidate_email, resume_score, skills, experience, resume_file, applied_at FROM applications WHERE status = ?',
        ('accepted',)
    ).fetchall()
    
    # Reference candidates hired through new system
    hired_refs = conn.execute(
        'SELECT rc.id, rc.name, rc.resume_score, rc.skills, rc.experience, rc.source_file, hh.hired_at '
        'FROM hiring_history hh '
        'JOIN reference_candidates rc ON hh.candidate_id = rc.id '
        'WHERE hh.status = ? '
        'ORDER BY hh.hired_at DESC',
        ('hired',)
    ).fetchall()
    
    conn.close()

    # Normalize both result sets to a common tuple structure:
    # (id, name, resume_score, skills, experience, source_file, hired_at)
    normalized = []
    for a in hired_apps:
        # a: (id, candidate_email, resume_score, skills, experience, resume_file, applied_at)
        candidate_name = a[1] or a[5] or 'Unknown'
        normalized.append((a[0], candidate_name, a[2], a[3], float(a[4]) if a[4] not in (None, '') else 0.0, a[5], a[6]))

    for r in hired_refs:
        # r already in order: (id, name, resume_score, skills, experience, source_file, hired_at)
        # Ensure experience is a float
        exp = r[4]
        try:
            exp_f = float(exp) if exp not in (None, '') else 0.0
        except Exception:
            exp_f = 0.0
        normalized.append((r[0], r[1], r[2], r[3], exp_f, r[5], r[6]))

    return render_template_string(HIRED_EMPLOYEES_TEMPLATE, hired=normalized)

@app.route('/view_all_candidates')
def view_all_candidates():
    """View all reference candidates with skill profiles and job matching"""
    if session.get('role') != 'manager':
        return redirect(url_for('home'))
    
    conn = get_db()
    candidates = conn.execute('SELECT * FROM reference_candidates ORDER BY resume_score DESC').fetchall()
    conn.close()
    
    # Generate dynamic job roles
    job_roles = generate_dynamic_job_roles()
    
    # Calculate job matches for each candidate
    job_matches = {}
    for candidate in candidates:
        matches = []
        candidate_skills_str = candidate[3] if candidate[3] else ""
        
        for role in job_roles:
            score, matching, missing = calculate_skill_match(candidate_skills_str, role['skills'])
            if score > 0:
                matches.append((role['name'], score))
        
        job_matches[candidate[0]] = sorted(matches, key=lambda x: x[1], reverse=True)
    
    # Get skill frequency for filtering - ONLY skills that candidates actually have
    skills_freq = {}
    for candidate in candidates:
        if candidate[3]:  # candidate[3] is skills column
            skills = [s.strip() for s in candidate[3].split(',')]
            for skill in skills:
                if not skill:
                    continue
                k = skill.strip().lower()
                if k == 'none':
                    continue
                skills_freq[k] = skills_freq.get(k, 0) + 1
    
    # Sort by frequency
    skills_freq = dict(sorted(skills_freq.items(), key=lambda x: x[1], reverse=True))
    
    return render_template_string(
        ALL_CANDIDATES_TEMPLATE, 
        candidates=candidates,
        job_matches=job_matches,
        skills_freq=skills_freq
    )

@app.route('/candidate/<candidate_id>')
def candidate_details(candidate_id):
    """View detailed candidate profile and hiring options"""
    if session.get('role') != 'manager':
        return redirect(url_for('home'))
    
    conn = get_db()
    candidate = conn.execute('SELECT * FROM reference_candidates WHERE id = ?', (candidate_id,)).fetchone()
    conn.close()
    
    if not candidate:
        flash('Candidate not found', 'error')
        return redirect(url_for('view_all_candidates'))
    
    # Generate available job roles
    job_roles = generate_dynamic_job_roles()
    
    # Calculate skill matching for each role
    available_roles = []
    candidate_skills_str = candidate[3] if candidate[3] else ""
    
    for role in job_roles:
        score, matching, missing = calculate_skill_match(candidate_skills_str, role['skills'])
        available_roles.append({
            'name': role['name'],
            'match_score': score,
            'required_skills': role['skills'],
            'matching_skills': matching,
            'missing_skills': missing
        })
    
    # Sort by match score descending
    available_roles = sorted(available_roles, key=lambda x: x['match_score'], reverse=True)
    
    return render_template_string(
        CANDIDATE_DETAILS_TEMPLATE,
        candidate=candidate,
        available_roles=available_roles
    )

@app.route('/hire_candidate/<candidate_id>', methods=['POST'])
def hire_candidate_for_role(candidate_id):
    """Hire a reference candidate for a specific role"""
    if session.get('role') != 'manager':
        return redirect(url_for('home'))
    
    role_name = request.form.get('role_name')
    
    if not role_name:
        flash('Please select a role', 'error')
        return redirect(url_for('candidate_details', candidate_id=candidate_id))
    
    conn = get_db()
    
    # Check if candidate already hired for this role
    existing = conn.execute(
        'SELECT * FROM hiring_history WHERE candidate_id = ? AND job_id = (SELECT id FROM job_postings WHERE job_title = ?)',
        (candidate_id, role_name)
    ).fetchone()
    
    if existing:
        flash(f'Candidate already hired for {role_name}', 'warning')
        conn.close()
        return redirect(url_for('candidate_details', candidate_id=candidate_id))
    
    # Get or create job posting for this role
    job = conn.execute('SELECT * FROM job_postings WHERE job_title = ?', (role_name,)).fetchone()
    
    if not job:
        # Create job posting if it doesn't exist
        job_id = str(uuid.uuid4())
        conn.execute(
            '''INSERT INTO job_postings (id, job_title, description, positions, manager_id, created_at, status) 
               VALUES (?, ?, ?, ?, ?, ?, ?)''',
            (job_id, role_name, f'Hiring for {role_name}', 1, session.get('user_id', 'system'), datetime.now(), 'active')
        )
    else:
        job_id = job[0]
    
    # Get candidate details
    candidate = conn.execute('SELECT * FROM reference_candidates WHERE id = ?', (candidate_id,)).fetchone()
    
    # Calculate skill match
    candidate_skills_str = candidate[3] if candidate[3] else ""
    job_roles = generate_dynamic_job_roles()
    role_obj = next((r for r in job_roles if r['name'] == role_name), None)
    
    if role_obj:
        match_score, _, _ = calculate_skill_match(candidate_skills_str, role_obj['skills'])
    else:
        match_score = candidate[2]  # Use overall resume score
    
    # Create hiring history record
    hiring_id = str(uuid.uuid4())
    conn.execute(
        '''INSERT INTO hiring_history (id, candidate_id, job_id, match_score, skill_score, hired_at, status) 
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (hiring_id, candidate_id, job_id, match_score, match_score, datetime.now(), 'hired')
    )
    
    conn.commit()
    conn.close()
    
    flash(f'✓ {candidate[1]} hired for {role_name}! (Skill Match: {match_score}%)', 'success')
    return redirect(url_for('hired_employees'))

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully', 'info')
    return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
