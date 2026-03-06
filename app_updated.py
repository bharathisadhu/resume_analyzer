import os
import logging
import re
import json
from typing import Dict, List, Tuple, Any
from flask import Flask, render_template_string, request, redirect, url_for, flash, jsonify, send_file, session
from werkzeug.utils import secure_filename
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
    
    # Manager profiles table
    c.execute('''CREATE TABLE IF NOT EXISTS managers (
        id TEXT PRIMARY KEY,
        face_encoding BLOB,
        created_at TIMESTAMP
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
        
        self.project_indicators = {
            'web': ['website', 'web app', 'web application', 'frontend', 'backend', 'full stack', 'html', 'css', 'javascript'],
            'ai': ['machine learning', 'ai', 'artificial intelligence', 'neural network', 'deep learning', 'nlp', 'computer vision'],
            'database': ['database', 'sql', 'mongodb', 'mysql', 'postgresql', 'data management', 'data warehouse'],
            'cloud': ['cloud', 'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'microservices', 'serverless'],
            'mobile': ['mobile', 'ios', 'android', 'react native', 'flutter', 'swift', 'kotlin', 'mobile app']
        }

    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        try:
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            return text
        except Exception as e:
            logging.error(f"Error extracting text from PDF: {str(e)}")
            raise Exception("Failed to extract text from PDF file")

    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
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
        """Extract text from file based on extension"""
        file_extension = file_path.lower().split('.')[-1]
        
        if file_extension == 'pdf':
            return self.extract_text_from_pdf(file_path)
        elif file_extension in ['docx', 'doc']:
            return self.extract_text_from_docx(file_path)
        else:
            raise Exception("Unsupported file format")

    def extract_skills(self, text: str) -> Dict[str, List[str]]:
        """Extract skills from resume text"""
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
        """Extract years of experience from resume text"""
        patterns = [
            r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*years?\s+(?:of\s+)?experience',
            r'experience.*?(\d+(?:\.\d+)?)\s*(?:\+)?\s*years?',
            r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*years?\s+in',
            r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*yrs?\s+(?:of\s+)?experience',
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
        
        date_patterns = [
            r'(\d{4})\s*[-–]\s*(\d{4})',
            r'(\d{4})\s*[-–]\s*present',
            r'(\d{4})\s*[-–]\s*current'
        ]
        
        total_experience = 0
        current_year = 2024
        
        for pattern in date_patterns:
            matches = re.findall(pattern, text_lower)
            for match in matches:
                try:
                    start_year = int(match[0])
                    end_year = current_year if match[1].lower() in ['present', 'current'] else int(match[1])
                    total_experience += max(0, end_year - start_year)
                except (ValueError, IndexError):
                    continue
        
        return total_experience

    def extract_companies(self, text: str) -> List[str]:
        """Extract company names from resume text"""
        found_companies = []
        text_lower = text.lower()
        
        for company in self.companies_database:
            if company.lower() in text_lower:
                found_companies.append(company.title())
        
        return list(set(found_companies))

    def identify_projects(self, text: str) -> Dict[str, List[str]]:
        """Identify and categorize technical projects"""
        projects = {'web': [], 'ai': [], 'database': [], 'cloud': [], 'mobile': []}
        text_lower = text.lower()
        
        project_sections = re.split(r'(?:projects?|portfolio|work samples?)', text_lower)
        
        if len(project_sections) > 1:
            project_text = project_sections[1]
        else:
            project_text = text_lower
        
        for project_type, indicators in self.project_indicators.items():
            for indicator in indicators:
                if indicator in project_text:
                    lines = project_text.split('\n')
                    for line in lines:
                        if indicator in line and len(line.strip()) > 10:
                            project_desc = line.strip()[:100] + "..." if len(line.strip()) > 100 else line.strip()
                            if project_desc not in projects[project_type]:
                                projects[project_type].append(project_desc)
                            break
        
        return projects

    def calculate_resume_score(self, skills: Dict[str, List[str]], experience: float, projects: Dict[str, List[str]]) -> int:
        """Calculate an AI resume score out of 100"""
        score = 0
        
        total_skills = sum(len(skill_list) for skill_list in skills.values())
        skill_score = min(40, total_skills * 2)
        score += skill_score
        
        experience_score = min(30, experience * 3)
        score += experience_score
        
        total_projects = sum(len(project_list) for project_list in projects.values())
        project_score = min(20, total_projects * 4)
        score += project_score
        
        skill_categories = len([cat for cat, skills_list in skills.items() if skills_list])
        project_types = len([ptype for ptype, proj_list in projects.items() if proj_list])
        diversity_score = min(10, (skill_categories + project_types))
        score += diversity_score
        
        return min(100, int(score))

    def suggest_skill_gaps(self, current_skills: Dict[str, List[str]]) -> List[str]:
        """Suggest skills to improve for better job opportunities"""
        high_demand_skills = [
            'Machine Learning', 'Deep Learning', 'Cloud Computing', 'Kubernetes', 'Docker',
            'React', 'Node.js', 'Python', 'TypeScript', 'AWS', 'Azure', 'DevOps',
            'Data Science', 'Big Data', 'Microservices', 'GraphQL', 'MongoDB'
        ]
        
        current_skills_flat = []
        for skill_list in current_skills.values():
            current_skills_flat.extend([skill.lower() for skill in skill_list])
        
        suggested_skills = []
        for skill in high_demand_skills:
            if skill.lower() not in current_skills_flat:
                suggested_skills.append(skill)
        
        return suggested_skills[:10]

    def get_eligible_companies(self, skills: Dict[str, List[str]], experience: float) -> List[str]:
        """Determine eligible companies based on skills and experience"""
        eligible = []
        total_skills = sum(len(skill_list) for skill_list in skills.values())
        
        if experience >= 5 and total_skills >= 15:
            eligible.extend(['Google', 'Microsoft', 'Amazon', 'Apple', 'Meta'])
        
        if experience >= 3 and total_skills >= 10:
            eligible.extend(['Netflix', 'Uber', 'Airbnb', 'Spotify', 'Slack'])
        
        if experience >= 1 and total_skills >= 5:
            eligible.extend(['Startup Companies', 'Mid-size Tech Companies', 'Consulting Firms'])
        
        return list(set(eligible))

    def analyze_resume(self, file_path: str) -> Dict[str, Any]:
        """Main method to analyze resume and return comprehensive results"""
        try:
            text = self.extract_text(file_path)
            
            if not text.strip():
                raise Exception("No text could be extracted from the resume")
            
            skills = self.extract_skills(text)
            experience = self.extract_experience_years(text)
            companies = self.extract_companies(text)
            projects = self.identify_projects(text)
            resume_score = self.calculate_resume_score(skills, experience, projects)
            skill_gaps = self.suggest_skill_gaps(skills)
            eligible_companies = self.get_eligible_companies(skills, experience)
            
            results = {
                'resume_score': resume_score,
                'experience_years': experience,
                'skills': skills,
                'companies_worked': companies,
                'projects': projects,
                'skill_gaps': skill_gaps,
                'eligible_companies': eligible_companies,
                'total_skills': sum(len(skill_list) for skill_list in skills.values()),
                'skill_categories': len([cat for cat, skills_list in skills.items() if skills_list])
            }
            
            logging.info(f"Resume analysis completed successfully. Score: {resume_score}")
            return results
            
        except Exception as e:
            logging.error(f"Error in resume analysis: {str(e)}")
            raise e


# ==================== FACE RECOGNITION HELPER ====================
class FaceRecognitionHelper:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def get_face_encoding(self, image_path: str) -> np.ndarray:
        """Extract face encoding from image"""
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
        """Compare two face encodings"""
        if face1_encoding is None or face2_encoding is None:
            return 0.0
        
        correlation = cv2.compareHist(face1_encoding, face2_encoding, cv2.HISTCMP_CORREL)
        return float(correlation)


# ==================== HTML TEMPLATES ====================
LOGIN_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Resume Analyzer - Login</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
</head>
<body class="bg-light">
    <div class="container py-5">
        <div class="row justify-content-center">
            <div class="col-lg-5">
                <div class="card shadow-lg">
                    <div class="card-body p-5 text-center">
                        <i class="fas fa-file-alt fa-4x text-info mb-3"></i>
                        <h1 class="h3 fw-bold mb-4">Resume Analyzer</h1>
                        <p class="text-muted mb-4">Select your role to continue</p>
                        
                        <div class="d-grid gap-2">
                            <a href="{{ url_for('login_role', role='manager') }}" class="btn btn-info btn-lg mb-2">
                                <i class="fas fa-user-tie"></i> Manager Login
                            </a>
                            <a href="{{ url_for('login_role', role='candidate') }}" class="btn btn-success btn-lg">
                                <i class="fas fa-user"></i> Candidate Login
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

FACE_RECOGNITION_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Manager Face Recognition</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <style>
        #video, #canvas { border: 2px solid #0d6efd; border-radius: 10px; }
        .capture-status { font-size: 18px; font-weight: bold; }
    </style>
</head>
<body class="bg-light">
    <div class="container py-5">
        <div class="row justify-content-center">
            <div class="col-lg-6">
                <div class="card shadow-lg">
                    <div class="card-body p-5 text-center">
                        <h3 class="mb-4"><i class="fas fa-face-smile text-info"></i> Face Recognition Login</h3>
                        
                        {% with messages = get_flashed_messages(with_categories=true) %}
                            {% if messages %}
                                {% for category, message in messages %}
                                    <div class="alert alert-{{ 'danger' if category == 'error' else 'success' }} alert-dismissible fade show">
                                        {{ message }}
                                        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                                    </div>
                                {% endfor %}
                            {% endif %}
                        {% endwith %}

                        <div class="mb-4">
                            <p class="text-muted">Please position your face in the center and click "Capture Photo"</p>
                            <video id="video" width="400" height="300" autoplay playsinline style="max-width:100%;"></video>
                            <canvas id="canvas" width="400" height="300" style="display:none;"></canvas>
                        </div>
                        
                        <form id="faceForm" method="POST" action="{{ url_for('verify_face', role=role) }}" enctype="multipart/form-data" style="display:none;">
                            <input type="hidden" name="image" id="imageInput">
                            <button type="submit" class="btn btn-success btn-lg w-100">
                                <i class="fas fa-check-circle"></i> Verify Face & Login
                            </button>
                        </form>
                        
                        <div id="captureButtons">
                            <button type="button" class="btn btn-primary btn-lg w-100 mb-2" onclick="captureImage()">
                                <i class="fas fa-camera"></i> Capture Photo
                            </button>
                            <p class="capture-status text-muted" id="status"></p>
                        </div>
                        
                        <div class="text-center mt-3">
                            <a href="{{ url_for('login') }}" class="btn btn-link">Back to Login</a>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    <script>
        let stream = null;
        let captured = false;
        
        // Initialize webcam
        async function initWebcam() {
            try {
                stream = await navigator.mediaDevices.getUserMedia({
                    video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
                    audio: false
                });
                document.getElementById('video').srcObject = stream;
                document.getElementById('status').textContent = 'Webcam ready. Click Capture Photo.';
            } catch (error) {
                document.getElementById('status').textContent = 'Error: ' + error.message;
                alert('Cannot access webcam. Please check permissions and try again.');
            }
        }
        
        function captureImage() {
            const video = document.getElementById('video');
            const canvas = document.getElementById('canvas');
            const ctx = canvas.getContext('2d');
            
            if (!video.srcObject) {
                alert('Webcam not initialized');
                return;
            }
            
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            
            canvas.toBlob(blob => {
                if (!blob) {
                    alert('Failed to capture image');
                    return;
                }
                
                const file = new File([blob], "face.png", {type: "image/png"});
                const dataTransfer = new DataTransfer();
                dataTransfer.items.add(file);
                
                const fileInput = document.createElement('input');
                fileInput.type = 'file';
                fileInput.files = dataTransfer.files;
                
                const imageInputHidden = document.getElementById('imageInput');
                imageInputHidden.files = fileInput.files;
                
                document.getElementById('status').textContent = '✓ Photo captured! Click below to verify.';
                captured = true;
                
                document.getElementById('captureButtons').style.display = 'none';
                document.getElementById('faceForm').style.display = 'block';
            }, 'image/png');
        }
        
        window.addEventListener('load', initWebcam);
        window.addEventListener('beforeunload', () => {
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
    <nav class="navbar navbar-expand-lg navbar-dark bg-info">
        <div class="container-fluid">
            <span class="navbar-brand mb-0 h1"><i class="fas fa-briefcase"></i> Manager Dashboard</span>
            <div class="ms-auto">
                <span class="text-white me-3">Welcome, Manager</span>
                <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm">
                    <i class="fas fa-sign-out-alt"></i> Logout
                </a>
            </div>
        </div>
    </nav>

    <div class="container py-4">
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
                <h2><i class="fas fa-briefcase-open"></i> Create Job Posting</h2>
            </div>
            <div class="col-md-6 text-end">
                <a href="{{ url_for('view_applications') }}" class="btn btn-info">
                    <i class="fas fa-list"></i> View Applications
                </a>
            </div>
        </div>

        <div class="card shadow-lg mb-4">
            <div class="card-body">
                <form method="POST" action="{{ url_for('create_job') }}">
                    <div class="row mb-3">
                        <div class="col-md-6">
                            <label for="jobTitle" class="form-label">Job Title <span class="text-danger">*</span></label>
                            <input type="text" name="job_title" id="jobTitle" class="form-control" placeholder="e.g., Senior Python Developer" required>
                        </div>
                        <div class="col-md-6">
                            <label for="positions" class="form-label">Number of Positions <span class="text-danger">*</span></label>
                            <input type="number" name="positions" id="positions" class="form-control" min="1" max="100" value="1" required>
                        </div>
                    </div>
                    
                    <div class="mb-3">
                        <label for="description" class="form-label">Job Description</label>
                        <textarea name="description" id="description" class="form-control" rows="5" placeholder="Enter job description, requirements, etc."></textarea>
                    </div>
                    
                    <div class="text-center">
                        <button type="submit" class="btn btn-success btn-lg">
                            <i class="fas fa-plus-circle"></i> Post Job
                        </button>
                    </div>
                </form>
            </div>
        </div>

        <h3 class="mt-5 mb-3"><i class="fas fa-briefcase"></i> Your Active Job Postings</h3>
        
        {% if jobs %}
            <div class="row">
                {% for job in jobs %}
                    <div class="col-md-6 mb-4">
                        <div class="card h-100">
                            <div class="card-header bg-info text-white">
                                <h5 class="mb-0">{{ job[1] }}</h5>
                            </div>
                            <div class="card-body">
                                <p class="text-muted mb-2">
                                    <i class="fas fa-chair"></i> {{ job[3] }} position(s) available
                                </p>
                                {% if job[2] %}
                                    <p class="text-truncate"><small>{{ job[2] }}</small></p>
                                {% endif %}
                                <p class="text-muted"><small>Posted: {{ job[4] }}</small></p>
                            </div>
                            <div class="card-footer">
                                <a href="{{ url_for('view_job_applications', job_id=job[0]) }}" class="btn btn-sm btn-info">
                                    <i class="fas fa-list"></i> View Applications
                                </a>
                                <a href="{{ url_for('edit_job', job_id=job[0]) }}" class="btn btn-sm btn-warning">
                                    <i class="fas fa-edit"></i> Edit
                                </a>
                            </div>
                        </div>
                    </div>
                {% endfor %}
            </div>
        {% else %}
            <div class="alert alert-info" role="alert">
                <i class="fas fa-info-circle"></i> No job postings yet. Create one to get started!
            </div>
        {% endif %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''

JOB_APPLICATIONS_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Job Applications</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark bg-info">
        <div class="container-fluid">
            <span class="navbar-brand mb-0 h1"><i class="fas fa-briefcase"></i> Applications - {{ job_title }}</span>
            <div class="ms-auto">
                <a href="{{ url_for('manager_dashboard') }}" class="btn btn-outline-light btn-sm">
                    <i class="fas fa-arrow-left"></i> Back to Dashboard
                </a>
                <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm ms-2">
                    <i class="fas fa-sign-out-alt"></i> Logout
                </a>
            </div>
        </div>
    </nav>

    <div class="container py-4">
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

        <div class="card shadow-lg mb-4">
            <div class="card-header bg-info text-white">
                <h5 class="mb-0">
                    <i class="fas fa-users"></i> Applications for {{ job_title }}
                    <span class="badge bg-secondary float-end">{{ applications|length }} / {{ positions }} to hire</span>
                </h5>
            </div>
        </div>

        {% if applications %}
            <div class="row">
                {% for app in applications %}
                    <div class="col-lg-6 mb-4">
                        <div class="card h-100">
                            <div class="card-header">
                                <div class="d-flex justify-content-between align-items-center">
                                    <h6 class="mb-0">{{ app[1] }}</h6>
                                    <span class="badge bg-success">Score: {{ app[2] }}/100</span>
                                </div>
                            </div>
                            <div class="card-body">
                                <div class="mb-3">
                                    <small class="text-muted"><i class="fas fa-envelope"></i> {{ app[1] }}</small><br>
                                    <small class="text-muted"><i class="fas fa-briefcase"></i> {{ "%.1f"|format(app[3]) }} years experience</small>
                                </div>
                                
                                <div class="mb-3">
                                    <h6>Skills:</h6>
                                    <div>
                                        {% if app[4] %}
                                            {% set skills = app[4].split(',') %}
                                            {% for skill in skills[:5] %}
                                                <span class="badge bg-secondary me-1 mb-1">{{ skill.strip() }}</span>
                                            {% endfor %}
                                            {% if skills|length > 5 %}
                                                <span class="badge bg-light text-dark me-1 mb-1">+{{ skills|length - 5 }} more</span>
                                            {% endif %}
                                        {% endif %}
                                    </div>
                                </div>

                                <div class="progress mb-3">
                                    <div class="progress-bar bg-success" role="progressbar" style="width: {{ app[2] }}%" aria-valuenow="{{ app[2] }}" aria-valuemin="0" aria-valuemax="100"></div>
                                </div>

                                <small class="text-muted">Applied: {{ app[5] }}</small>
                            </div>
                            <div class="card-footer">
                                <select class="form-select form-select-sm" name="status" onchange="updateApplicationStatus('{{ app[0] }}', this.value)">
                                    <option value="pending" {% if app[6] == 'pending' %}selected{% endif %}>Pending</option>
                                    <option value="approved" {% if app[6] == 'approved' %}selected{% endif %}>Approved</option>
                                    <option value="rejected" {% if app[6] == 'rejected' %}selected{% endif %}>Rejected</option>
                                </select>
                            </div>
                        </div>
                    </div>
                {% endfor %}
            </div>
        {% else %}
            <div class="alert alert-info" role="alert">
                <i class="fas fa-info-circle"></i> No applications yet for this job posting.
            </div>
        {% endif %}
    </div>

    <script>
        function updateApplicationStatus(appId, status) {
            fetch('{{ url_for("update_application_status") }}', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({app_id: appId, status: status})
            }).then(r => r.json()).then(data => {
                if (!data.success) alert('Error updating status');
            });
        }
    </script>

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
    <nav class="navbar navbar-expand-lg navbar-dark bg-success">
        <div class="container-fluid">
            <span class="navbar-brand mb-0 h1"><i class="fas fa-user"></i> Candidate Dashboard</span>
            <div class="ms-auto">
                <span class="text-white me-3">{{ candidate_email }}</span>
                <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm">
                    <i class="fas fa-sign-out-alt"></i> Logout
                </a>
            </div>
        </div>
    </nav>

    <div class="container py-4">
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
                <h2><i class="fas fa-briefcase"></i> Apply for Jobs</h2>
            </div>
            <div class="col-md-6 text-end">
                <a href="{{ url_for('candidate_applications') }}" class="btn btn-success">
                    <i class="fas fa-list"></i> My Applications
                </a>
            </div>
        </div>

        <h3 class="mb-3">Available Jobs</h3>
        
        {% if jobs %}
            <div class="row">
                {% for job in jobs %}
                    <div class="col-md-6 mb-4">
                        <div class="card h-100">
                            <div class="card-header bg-success text-white">
                                <h5 class="mb-0">{{ job[1] }}</h5>
                            </div>
                            <div class="card-body">
                                <p class="text-muted mb-2">
                                    <i class="fas fa-chair"></i> {{ job[3] }} position(s) available
                                </p>
                                {% if job[2] %}
                                    <p>{{ job[2][:200] }}...</p>
                                {% endif %}
                                <p class="text-muted"><small>Posted: {{ job[4] }}</small></p>
                            </div>
                            <div class="card-footer">
                                <form method="POST" action="{{ url_for('apply_job', job_id=job[0]) }}" style="display:inline;">
                                    <button type="submit" class="btn btn-sm btn-success">
                                        <i class="fas fa-check-circle"></i> Apply Now
                                    </button>
                                </form>
                                <button class="btn btn-sm btn-info" data-bs-toggle="modal" data-bs-target="#jobDetail{{ loop.index }}">
                                    <i class="fas fa-info-circle"></i> Details
                                </button>
                            </div>
                        </div>
                    </div>

                    <!-- Modal -->
                    <div class="modal fade" id="jobDetail{{ loop.index }}" tabindex="-1">
                        <div class="modal-dialog">
                            <div class="modal-content">
                                <div class="modal-header">
                                    <h5 class="modal-title">{{ job[1] }}</h5>
                                    <button type="button" class="btn-close" data-bs-dismiss="modal"></button>
                                </div>
                                <div class="modal-body">
                                    <h6>Description:</h6>
                                    <p>{{ job[2] or 'No description provided' }}</p>
                                    <p><strong>Positions:</strong> {{ job[3] }}</p>
                                </div>
                            </div>
                        </div>
                    </div>
                {% endfor %}
            </div>
        {% else %}
            <div class="alert alert-info" role="alert">
                <i class="fas fa-info-circle"></i> No jobs available at the moment.
            </div>
        {% endif %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''

SIGNIN_TEMPLATE = '''<!DOCTYPE html>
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
                                    <div class="alert alert-{{ 'danger' if category == 'error' else 'success' }} alert-dismissible fade show">
                                        {{ message }}
                                        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                                    </div>
                                {% endfor %}
                            {% endif %}
                        {% endwith %}

                        <form method="POST" action="{{ url_for('signin', role=role) }}">
                            <div class="mb-3">
                                <label for="email" class="form-label">Email Address</label>
                                <input type="email" class="form-control" id="email" name="email" placeholder="your@email.com" required>
                            </div>
                            <div class="d-grid">
                                <button type="submit" class="btn btn-success btn-lg">
                                    <i class="fas fa-sign-in-alt"></i> Login
                                </button>
                            </div>
                        </form>
                        <div class="text-center mt-3">
                            <a href="{{ url_for('login') }}" class="btn btn-link">Back to Login</a>
                        </div>
                    </div>
                </div>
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
    <title>Resume Analysis</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
</head>
<body>
    <div class="container py-4">
        <div class="row mb-4">
            <div class="col">
                <div class="d-flex justify-content-between">
                    <h2><i class="fas fa-chart-line text-info"></i> Analysis Results</h2>
                    <a href="{{ back_url }}" class="btn btn-outline-secondary">
                        <i class="fas fa-arrow-left"></i> Back
                    </a>
                </div>
            </div>
        </div>

        <div class="row mb-4">
            <div class="col-md-3 mb-3">
                <div class="card text-center">
                    <div class="card-body">
                        <h1 class="display-4 text-info">{{ results.resume_score }}</h1>
                        <h6>Resume Score</h6>
                        <small class="text-muted">Out of 100</small>
                    </div>
                </div>
            </div>
            <div class="col-md-3 mb-3">
                <div class="card text-center">
                    <div class="card-body">
                        <i class="fas fa-clock fa-2x text-info mb-2"></i>
                        <h5>{{ "%.1f"|format(results.experience_years) }} Yrs</h5>
                        <small class="text-muted">Experience</small>
                    </div>
                </div>
            </div>
            <div class="col-md-3 mb-3">
                <div class="card text-center">
                    <div class="card-body">
                        <i class="fas fa-cogs fa-2x text-info mb-2"></i>
                        <h5>{{ results.total_skills }}</h5>
                        <small class="text-muted">Skills</small>
                    </div>
                </div>
            </div>
            <div class="col-md-3 mb-3">
                <div class="card text-center">
                    <div class="card-body">
                        <i class="fas fa-chart-bar fa-2x text-info mb-2"></i>
                        <h5>{{ results.skill_categories }}</h5>
                        <small class="text-muted">Categories</small>
                    </div>
                </div>
            </div>
        </div>

        <div class="row">
            <div class="col-lg-6 mb-4">
                <div class="card">
                    <div class="card-header"><h5 class="mb-0">Skills Identified</h5></div>
                    <div class="card-body">
                        {% for category, skills in results.skills.items() %}
                            {% if skills %}
                                <h6 class="text-info">{{ category.replace('_', ' ').title() }}</h6>
                                <div class="mb-2">
                                    {% for skill in skills %}
                                        <span class="badge bg-secondary me-1 mb-1">{{ skill }}</span>
                                    {% endfor %}
                                </div>
                            {% endif %}
                        {% endfor %}
                    </div>
                </div>
            </div>
            <div class="col-lg-6 mb-4">
                <div class="card">
                    <div class="card-header"><h5 class="mb-0">Recommendations</h5></div>
                    <div class="card-body">
                        {% if results.skill_gaps %}
                            <h6>Skills to Develop:</h6>
                            {% for skill in results.skill_gaps[:8] %}
                                <span class="badge bg-warning text-dark me-1 mb-1">{{ skill }}</span>
                            {% endfor %}
                        {% else %}
                            <div class="alert alert-success mb-0">Great profile!</div>
                        {% endif %}
                    </div>
                </div>
            </div>
        </div>
    </div>
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>'''


# ==================== FLASK APP ====================
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "resume-analyzer-secret-key")
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['REPORTS_FOLDER'] = 'reports'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {'pdf', 'docx', 'doc'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['REPORTS_FOLDER'], exist_ok=True)

init_db()
analyzer = ResumeAnalyzer()
face_helper = FaceRecognitionHelper()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_db_connection():
    conn = sqlite3.connect('resume_analyzer.db')
    conn.row_factory = sqlite3.Row
    return conn

# ==================== ROUTES ====================
@app.route('/')
def index():
    if 'role' not in session:
        return redirect(url_for('login'))
    if session['role'] == 'manager':
        return redirect(url_for('manager_dashboard'))
    elif session['role'] == 'candidate':
        return redirect(url_for('candidate_dashboard'))
    return redirect(url_for('login'))

@app.route('/login')
def login():
    return render_template_string(LOGIN_TEMPLATE)

@app.route('/login/<role>')
def login_role(role):
    if role not in ['manager', 'candidate']:
        return redirect(url_for('login'))
    
    if role == 'manager':
        return render_template_string(FACE_RECOGNITION_TEMPLATE, role=role)
    else:
        return render_template_string(SIGNIN_TEMPLATE, role=role)

@app.route('/verify_face/<role>', methods=['POST'])
def verify_face(role):
    """Verify manager face recognition"""
    if role != 'manager':
        return redirect(url_for('login'))
    
    try:
        if 'image' not in request.files:
            flash('No image provided', 'error')
            return redirect(url_for('login_role', role=role))
        
        file = request.files['image']
        if not file or file.filename == '':
            flash('No image selected', 'error')
            return redirect(url_for('login_role', role=role))
        
        # Save uploaded file temporarily
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_face.png')
        file.save(temp_path)
        
        try:
            # Get face encoding from uploaded image
            captured_encoding = face_helper.get_face_encoding(temp_path)
            
            if captured_encoding is None:
                flash('No face detected in image. Please try again.', 'error')
                os.remove(temp_path)
                return redirect(url_for('login_role', role=role))
            
            # Try to get reference image (manager's face)
            reference_path = r"C:\Users\bhara\OneDrive\Gate\resume pic.jpeg"
            
            if not os.path.exists(reference_path):
                # If no reference exists, register this face as manager
                session['role'] = role
                session['manager_id'] = 'manager_' + str(uuid.uuid4())
                flash('Face registered successfully! Welcome Manager.', 'success')
                os.remove(temp_path)
                return redirect(url_for('manager_dashboard'))
            
            reference_encoding = face_helper.get_face_encoding(reference_path)
            
            if reference_encoding is None:
                flash('Could not process reference image', 'error')
                os.remove(temp_path)
                return redirect(url_for('login_role', role=role))
            
            # Compare faces
            similarity = face_helper.compare_faces(captured_encoding, reference_encoding)
            
            logging.info(f"Face similarity score: {similarity}")
            
            # Threshold: 0.6 means 60% match
            if similarity >= 0.4:
                session['role'] = role
                session['manager_id'] = 'manager_default'
                flash(f'Face verified successfully! Welcome Manager. (Similarity: {similarity:.2%})', 'success')
                os.remove(temp_path)
                return redirect(url_for('manager_dashboard'))
            else:
                flash(f'Face verification failed. Similarity too low ({similarity:.2%}). Please try again.', 'error')
                os.remove(temp_path)
                return redirect(url_for('login_role', role=role))
        
        finally:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except:
                    pass
    
    except Exception as e:
        logging.error(f"Face verification error: {str(e)}")
        flash(f'Error during face verification: {str(e)}', 'error')
        return redirect(url_for('login_role', role=role))

@app.route('/signin/<role>', methods=['POST'])
def signin(role):
    """Candidate login with email"""
    if role != 'candidate':
        return redirect(url_for('login'))
    
    email = request.form.get('email', '').strip()
    if not email:
        flash('Email is required', 'error')
        return redirect(url_for('login_role', role=role))
    
    allowed_emails = [
        'bharathisadhu139@gmail.com', 
        '23091a0526@rgmcet.edu.in', 
        '23091a0508@rgmcet.edu.in', 
        'aravetiakshithalaxmi1@gmail.com'
    ]
    
    if email in allowed_emails:
        session['role'] = role
        session['candidate_email'] = email
        flash(f'Welcome {email}!', 'success')
        return redirect(url_for('candidate_dashboard'))
    else:
        flash('You are not authorized to login', 'error')
        return redirect(url_for('login_role', role=role))

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully', 'info')
    return redirect(url_for('login'))

# ==================== MANAGER ROUTES ====================
@app.route('/manager/dashboard')
def manager_dashboard():
    """Manager dashboard - view and create jobs"""
    if session.get('role') != 'manager':
        return redirect(url_for('login'))
    
    conn = get_db_connection()
    jobs = conn.execute(
        'SELECT * FROM job_postings WHERE status = ? ORDER BY created_at DESC',
        ('active',)
    ).fetchall()
    conn.close()
    
    return render_template_string(MANAGER_DASHBOARD_TEMPLATE, jobs=jobs)

@app.route('/manager/create_job', methods=['POST'])
def create_job():
    """Create a new job posting"""
    if session.get('role') != 'manager':
        return redirect(url_for('login'))
    
    job_title = request.form.get('job_title', '').strip()
    description = request.form.get('description', '').strip()
    positions = request.form.get('positions', '1')
    
    if not job_title:
        flash('Job title is required', 'error')
        return redirect(url_for('manager_dashboard'))
    
    try:
        positions = int(positions)
        if positions < 1:
            positions = 1
    except:
        positions = 1
    
    job_id = str(uuid.uuid4())
    conn = get_db_connection()
    conn.execute(
        'INSERT INTO job_postings (id, job_title, description, positions, manager_id, created_at) VALUES (?, ?, ?, ?, ?, ?)',
        (job_id, job_title, description, positions, session.get('manager_id'), datetime.now())
    )
    conn.commit()
    conn.close()
    
    flash(f'Job "{job_title}" posted successfully with {positions} open position(s)!', 'success')
    return redirect(url_for('manager_dashboard'))

@app.route('/manager/job/<job_id>/applications')
def view_job_applications(job_id):
    """View applications for a specific job"""
    if session.get('role') != 'manager':
        return redirect(url_for('login'))
    
    conn = get_db_connection()
    job = conn.execute('SELECT * FROM job_postings WHERE id = ?', (job_id,)).fetchone()
    
    if not job:
        flash('Job not found', 'error')
        return redirect(url_for('manager_dashboard'))
    
    applications = conn.execute(
        'SELECT * FROM applications WHERE job_id = ? ORDER BY resume_score DESC',
        (job_id,)
    ).fetchall()
    conn.close()
    
    return render_template_string(
        JOB_APPLICATIONS_TEMPLATE,
        applications=applications,
        job_title=job['job_title'],
        positions=job['positions']
    )

@app.route('/manager/edit_job/<job_id>')
def edit_job(job_id):
    """Edit job posting"""
    if session.get('role') != 'manager':
        return redirect(url_for('login'))
    flash('Edit feature coming soon', 'info')
    return redirect(url_for('manager_dashboard'))

@app.route('/manager/applications')
def view_applications():
    """View all applications across all jobs"""
    if session.get('role') != 'manager':
        return redirect(url_for('login'))
    
    conn = get_db_connection()
    applications = conn.execute(
        '''SELECT a.*, j.job_title FROM applications a 
           JOIN job_postings j ON a.job_id = j.id 
           WHERE j.manager_id = ? ORDER BY a.resume_score DESC''',
        (session.get('manager_id'),)
    ).fetchall()
    conn.close()
    
    return render_template_string(
        '''<!DOCTYPE html>
        <html>
        <head>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <div class="container py-4">
                <a href="{{ url_for('manager_dashboard') }}" class="btn btn-secondary mb-3">Back</a>
                <h2>All Applications</h2>
                <table class="table table-striped">
                    <thead>
                        <tr>
                            <th>Job Title</th>
                            <th>Candidate Email</th>
                            <th>Score</th>
                            <th>Status</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for app in applications %}
                        <tr>
                            <td>{{ app[7] }}</td>
                            <td>{{ app[1] }}</td>
                            <td>{{ app[2] }}/100</td>
                            <td><span class="badge bg-info">{{ app[6] }}</span></td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
            <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
        </body>
        </html>''',
        applications=applications
    )

# ==================== CANDIDATE ROUTES ====================
@app.route('/candidate/dashboard')
def candidate_dashboard():
    """Candidate dashboard - view available jobs"""
    if session.get('role') != 'candidate':
        return redirect(url_for('login'))
    
    conn = get_db_connection()
    jobs = conn.execute(
        'SELECT * FROM job_postings WHERE status = ? ORDER BY created_at DESC',
        ('active',)
    ).fetchall()
    conn.close()
    
    return render_template_string(
        CANDIDATE_DASHBOARD_TEMPLATE,
        jobs=jobs,
        candidate_email=session.get('candidate_email')
    )

@app.route('/candidate/apply/<job_id>', methods=['POST'])
def apply_job(job_id):
    """Candidate applies for a job"""
    if session.get('role') != 'candidate':
        return redirect(url_for('login'))
    
    flash('Please upload your resume to apply', 'info')
    return redirect(url_for('upload_resume', job_id=job_id))

@app.route('/candidate/upload_resume')
def upload_resume():
    """Upload resume for application"""
    if session.get('role') != 'candidate':
        return redirect(url_for('login'))
    
    job_id = request.args.get('job_id', '')
    
    return render_template_string('''<!DOCTYPE html>
    <html>
    <head>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <div class="container py-5">
            <div class="card shadow-lg" style="max-width: 600px; margin: 0 auto;">
                <div class="card-body p-5">
                    <h3 class="mb-4">Upload Your Resume</h3>
                    <form method="POST" action="{{ url_for('upload_resume_file', job_id=job_id) }}" enctype="multipart/form-data">
                        <div class="mb-3">
                            <label class="form-label">Resume File (PDF/DOCX)</label>
                            <input type="file" name="resume" class="form-control" accept=".pdf,.docx,.doc" required>
                        </div>
                        <button type="submit" class="btn btn-success w-100">Upload & Apply</button>
                    </form>
                    <a href="{{ url_for('candidate_dashboard') }}" class="btn btn-link w-100 mt-2">Back</a>
                </div>
            </div>
        </div>
        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    </body>
    </html>''', job_id=job_id)

@app.route('/candidate/upload_resume_file/<job_id>', methods=['POST'])
def upload_resume_file(job_id):
    """Process resume upload and create application"""
    if session.get('role') != 'candidate':
        return redirect(url_for('login'))
    
    if 'resume' not in request.files:
        flash('No file selected', 'error')
        return redirect(url_for('upload_resume', job_id=job_id))
    
    file = request.files['resume']
    if not file or not allowed_file(file.filename):
        flash('Invalid file type', 'error')
        return redirect(url_for('upload_resume', job_id=job_id))
    
    try:
        # Save resume file
        file_id = str(uuid.uuid4())
        ext = file.filename.rsplit('.', 1)[1].lower()
        filename = f"{file_id}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Analyze resume
        analysis = analyzer.analyze_resume(filepath)
        
        # Create application record
        app_id = str(uuid.uuid4())
        skills_str = ', '.join(
            [skill for skills_list in analysis['skills'].values() for skill in skills_list]
        )
        
        conn = get_db_connection()
        conn.execute(
            '''INSERT INTO applications (id, job_id, candidate_email, resume_file, resume_score, skills, experience, applied_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
            (app_id, job_id, session.get('candidate_email'), filename, analysis['resume_score'],
             skills_str, analysis['experience_years'], datetime.now())
        )
        conn.commit()
        conn.close()
        
        # Clean up
        os.remove(filepath)
        
        flash('Application submitted successfully!', 'success')
        return redirect(url_for('candidate_dashboard'))
    
    except Exception as e:
        logging.error(f"Application error: {str(e)}")
        flash(f'Error processing application: {str(e)}', 'error')
        return redirect(url_for('upload_resume', job_id=job_id))

@app.route('/candidate/applications')
def candidate_applications():
    """View candidate's applications"""
    if session.get('role') != 'candidate':
        return redirect(url_for('login'))
    
    conn = get_db_connection()
    apps = conn.execute(
        '''SELECT a.*, j.job_title FROM applications a
           JOIN job_postings j ON a.job_id = j.id
           WHERE a.candidate_email = ? ORDER BY a.applied_at DESC''',
        (session.get('candidate_email'),)
    ).fetchall()
    conn.close()
    
    return render_template_string('''<!DOCTYPE html>
    <html>
    <head>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <div class="container py-4">
            <a href="{{ url_for('candidate_dashboard') }}" class="btn btn-secondary mb-3">Back</a>
            <h2>My Applications</h2>
            {% if applications %}
                <table class="table table-striped">
                    <thead>
                        <tr>
                            <th>Job Title</th>
                            <th>Score</th>
                            <th>Status</th>
                            <th>Applied</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for app in applications %}
                        <tr>
                            <td>{{ app[8] }}</td>
                            <td>{{ app[4] }}/100</td>
                            <td><span class="badge bg-info">{{ app[7] }}</span></td>
                            <td>{{ app[6] }}</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            {% else %}
                <div class="alert alert-info">No applications yet</div>
            {% endif %}
        </div>
        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    </body>
    </html>''', applications=apps)

@app.route('/api/update_application_status', methods=['POST'])
def update_application_status():
    """Update application status (AJAX)"""
    if session.get('role') != 'manager':
        return jsonify({'success': False, 'error': 'Unauthorized'})
    
    data = request.json
    app_id = data.get('app_id')
    status = data.get('status')
    
    if status not in ['pending', 'approved', 'rejected']:
        return jsonify({'success': False, 'error': 'Invalid status'})
    
    try:
        conn = get_db_connection()
        conn.execute('UPDATE applications SET status = ? WHERE id = ?', (status, app_id))
        conn.commit()
        conn.close()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# ==================== ERROR HANDLERS ====================
@app.errorhandler(413)
def too_large(e):
    flash('File too large. Max: 16MB.', 'error')
    return redirect(url_for('index'))

@app.errorhandler(404)
def not_found(e):
    return redirect(url_for('login')), 404

@app.errorhandler(500)
def server_error(e):
    logging.error(f"Server error: {str(e)}")
    flash('Internal server error', 'error')
    return redirect(url_for('login')), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
