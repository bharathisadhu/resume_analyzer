import re
import os
import logging
from typing import Dict, List, Tuple, Any
import PyPDF2
import docx
from io import StringIO

class ResumeAnalyzer:
    def __init__(self):
        # Predefined skill categories and keywords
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
        
        # Company database for matching
        self.companies_database = [
            'google', 'microsoft', 'apple', 'amazon', 'facebook', 'meta', 'netflix', 'tesla',
            'uber', 'airbnb', 'spotify', 'slack', 'zoom', 'salesforce', 'oracle', 'ibm',
            'intel', 'nvidia', 'adobe', 'twitter', 'linkedin', 'snapchat', 'dropbox',
            'palantir', 'stripe', 'square', 'coinbase', 'shopify', 'atlassian', 'github'
        ]
        
        # Project type indicators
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
                # Use word boundaries to avoid partial matches
                pattern = r'\b' + re.escape(skill.lower()) + r'\b'
                if re.search(pattern, text_lower):
                    found_skills[category].append(skill.title())
        
        return found_skills

    def extract_experience_years(self, text: str) -> float:
        """Extract years of experience from resume text"""
        # Patterns to match experience mentions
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
        
        # Return the maximum years found, or estimate from work history
        if years:
            return max(years)
        
        # Try to estimate from date ranges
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
        
        # Try to extract other company names using common patterns
        company_patterns = [
            r'(?:at|@)\s+([A-Z][a-zA-Z\s&.,]+(?:Inc|LLC|Corp|Ltd|Co)?)',
            r'([A-Z][a-zA-Z\s&.,]+(?:Inc|LLC|Corp|Ltd|Co))',
        ]
        
        for pattern in company_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                company_name = match.strip()
                if len(company_name) > 2 and company_name not in found_companies:
                    found_companies.append(company_name)
        
        return list(set(found_companies))

    def identify_projects(self, text: str) -> Dict[str, List[str]]:
        """Identify and categorize technical projects"""
        projects = {'web': [], 'ai': [], 'database': [], 'cloud': [], 'mobile': []}
        text_lower = text.lower()
        
        # Look for project sections
        project_sections = re.split(r'(?:projects?|portfolio|work samples?)', text_lower)
        
        if len(project_sections) > 1:
            project_text = project_sections[1]
        else:
            project_text = text_lower
        
        for project_type, indicators in self.project_indicators.items():
            for indicator in indicators:
                if indicator in project_text:
                    # Try to extract project names/descriptions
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
        
        # Skills scoring (40 points max)
        total_skills = sum(len(skill_list) for skill_list in skills.values())
        skill_score = min(40, total_skills * 2)  # 2 points per skill, max 40
        score += skill_score
        
        # Experience scoring (30 points max)
        experience_score = min(30, experience * 3)  # 3 points per year, max 30
        score += experience_score
        
        # Projects scoring (20 points max)
        total_projects = sum(len(project_list) for project_list in projects.values())
        project_score = min(20, total_projects * 4)  # 4 points per project type, max 20
        score += project_score
        
        # Diversity bonus (10 points max)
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
        
        return suggested_skills[:10]  # Return top 10 suggestions

    def get_eligible_companies(self, skills: Dict[str, List[str]], experience: float) -> List[str]:
        """Determine eligible companies based on skills and experience"""
        eligible = []
        total_skills = sum(len(skill_list) for skill_list in skills.values())
        
        # Define company tiers based on requirements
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
            # Extract text
            text = self.extract_text(file_path)
            
            if not text.strip():
                raise Exception("No text could be extracted from the resume")
            
            # Perform analysis
            skills = self.extract_skills(text)
            experience = self.extract_experience_years(text)
            companies = self.extract_companies(text)
            projects = self.identify_projects(text)
            resume_score = self.calculate_resume_score(skills, experience, projects)
            skill_gaps = self.suggest_skill_gaps(skills)
            eligible_companies = self.get_eligible_companies(skills, experience)
            
            # Prepare results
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