from flask import Flask, request, jsonify,send_from_directory
from flask_cors import CORS
import os
import pdfplumber
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
import gensim
import subprocess
from fpdf import FPDF

import re
import spacy
from nltk.corpus import stopwords
import nltk
import joblib
import numpy as np
# scaler = joblib.load('scaler.pkl')
scaler = joblib.load('scaler_1100.pkl')
app = Flask(__name__)
CORS(app)
# MODEL_PATH = '../models/ann_model.h5' 
# model = tf.keras.models.load_model(MODEL_PATH)

MODEL_PATH = 'ann_model1100.h5' 
model = tf.keras.models.load_model(MODEL_PATH)
# word2vec_model = gensim.models.Word2Vec.load("path/to/word2vec.model")

# word2vec_model_skill_set = gensim.models.Word2Vec.load('../Models/word2vec_skills.model')
# word2vec_model_description = gensim.models.Word2Vec.load('../Models/word2vec_description.model')
# word2vec_model_extracted_skills = gensim.models.Word2Vec.load('../Models/word2vec_extracted_skills.model')
# word2vec_model_extracted_branch = gensim.models.Word2Vec.load('../Models/word2vec_branch.model')

word2vec_model_skill_set = gensim.models.Word2Vec.load('../Models/word2vec_skills_1100.model')
word2vec_model_description = gensim.models.Word2Vec.load('../Models/word2vec_description_1100.model')
word2vec_model_extracted_skills = gensim.models.Word2Vec.load('../Models/word2vec_extracted_skills_1100.model')
word2vec_model_extracted_branch = gensim.models.Word2Vec.load('../Models/word2vec_branch_1100.model')

nlp = spacy.load("en_core_web_sm")
nltk.download('stopwords')
stop_words = set(stopwords.words("english"))

def read_resume(file):
    file.seek(0)  # Reset the file pointer to the beginning
    file_content = file.read()
    file_hash = hash(file_content)

    try:
        with pdfplumber.open(file) as pdf:
            text = ''
            for page in pdf.pages:
                text += page.extract_text() or ''  # Handle cases where text extraction fails
        if not text.strip():
            print(f"No text extracted from the uploaded file")
        # Cache the read resume
        #resume_cache[file_hash] = text.strip()
        return text.strip()
    except Exception as e:
        print(f"Error reading resume: {e}")
        return ''

# def process_input(resume_text, description, skills):
#     # Create embeddings using your Word2Vec model and pre-process as before
#     # Example embeddings setup:
#     resume_emb = np.mean([word2vec_model.wv[word] for word in resume_text.split() if word in word2vec_model.wv], axis=0)
#     description_emb = ...
#     skills_emb = ...
#     return np.concatenate([resume_emb, description_emb, skills_emb])

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    doc = nlp(text)
    return " ".join([token.lemma_ for token in doc if token.text not in stop_words and not token.is_space])

# def extract_skills_from_resume(resume_text, skills_set):
#     resume_text = resume_text.lower()
#     extracted_skills = {skill for skill in skills_set if re.search(rf"{re.escape(skill)}", resume_text)}
#     return list(extracted_skills) if extracted_skills else ["Null"]

def extract_skills_from_resume(resume_text, skills_set):
    # Convert resume text to lowercase for case-insensitive matching
    if isinstance(skills_set, str):
        skills_set = skills_set.split()
    resume_text = resume_text.lower()

    # Initialize a set to hold matching skills
    extracted_skills = set()

    # Check each skill in skills_set to see if it's present in the resume text
    for skill in skills_set:
        # Use regex to look for exact word matches to avoid partial matches
        if re.search(rf"{re.escape(skill)}", resume_text):
            extracted_skills.add(skill)

    if not extracted_skills:
        return ["Null"]

    return list(extracted_skills)

# def extract_branch(resume_text):
#     branch_keywords = {
#         "Computer Science Engineering": r"computer science",
#         "Electrical Engineering": r"electrical|eee",
#         "Mechanical Engineering": r"mechanical",
#         "Civil Engineering": r"civil",
#         "Electronics and Communication Engineering": r"electronics|ece|electronic",
#         "Mining Engineering": r"mining|mine",
#         "Chemical Engineering": r"chemical",
#         "Metallurgy Engineering": r"metallurgical|material",
#     }
#     resume_text = resume_text.lower()[:100]
#     for branch, pattern in branch_keywords.items():
#         if re.search(pattern, resume_text, re.IGNORECASE):
#             return branch
#     return "Null"

import re

def extract_branch(resume_text):
    branch_keywords = {
        "Computer Science Engineering": r"computer science",
        "Electrical Engineering": r"electrical|eee",
        "Mechanical Engineering": r"mechanical",
        "Civil Engineering": r"civil",
        "Electronics and Communication Engineering": r"electronics|ece|electronic",
        "Mining Engineering": r"mining|mine",
        "Chemical Engineering": r"chemical",
        "Metallurgy Engineering": r"metallurgical|material",
    }
    
    # Convert resume text to lowercase for case-insensitive matching
    resume_text = resume_text.lower()
    
    # Process the resume text in chunks of 100 characters
    for i in range(0, len(resume_text), 100):
        chunk = resume_text[i:i + 100]
        
        # Check if any branch keyword matches the current chunk
        for branch, pattern in branch_keywords.items():
            if re.search(pattern, chunk, re.IGNORECASE):
                return branch
    
    return "Null"


def get_embedding(model, words):
    embeddings = [model.wv[word] for word in words if word in model.wv]
    return np.mean(embeddings, axis=0) if embeddings else np.zeros(model.vector_size)

@app.route('/')
def index():
    return "Welcome to the resume processing application!"

@app.route('/favicon.ico')
def favicon():
    return '', 204  # Return an empty response to suppress the error






all_skills = [
    # General Engineering Skills
    "problem solving", "analytical thinking", "team collaboration", "project management",
    "communication skills", "technical documentation", "data analysis", "research and development",

    # Computer Science and Software Engineering
    "python", "java", "c++", "c#", "javascript", "html", "css", "react", "node.js","node",
    "sql", "mongodb", "postgresql", "git", "github", "gitlab", "aws", "azure","sql","nlp"
    "google cloud", "tensorflow", "pytorch", "scikit-learn", "docker", "kubernetes",
    "linux", "machine learning", "deep learning", "natural language processing", "cybersecurity",
    "blockchain", "agile development", "devops", "microservices architecture",
    "artificial intelligence", "software testing", "unit testing", "integration testing",
    "continuous integration/continuous deployment (CI/CD)", "system design", "object-oriented programming","c","express","oop","oops","socket","dsa","data structures","frontend","backend","fullstack"

    # Electrical and Electronics Engineering
    "circuit design", "pcb design", "arduino", "raspberry pi", "matlab", "simulink",
    "embedded systems", "vhdl", "verilog", "fpga programming", "power electronics",
    "signal processing", "microcontrollers", "analog electronics", "digital electronics",
    "control systems", "electrical machines", "plc programming", "labview",

    # Electronics and Communication Engineering
    "digital communication", "analog communication", "wireless communication",
    "antenna design", "rf engineering", "telecommunication systems",
    "signal processing", "vlsi design", "embedded systems", "iot development",
    "sensor technology", "microwave engineering", "network protocols", "satellite communication",

    # Mechanical Engineering
    "autocad", "solidworks", "catia", "ansys", "matlab", "finite element analysis (fea)",
    "mechanical design", "thermodynamics", "fluid mechanics", "hvac systems",
    "product lifecycle management (plm)", "3d modeling", "robotics", "manufacturing processes",
    "quality control", "material science",

    # Civil Engineering
    "autocad", "staad.pro", "etabs", "revit", "sap2000", "construction management",
    "surveying", "geotechnical engineering", "environmental engineering",
    "building information modeling (bim)", "transportation engineering", "structural analysis",
    "quantity surveying", "road design", "bridge engineering", "water resource management",

    # Chemical Engineering
    "process simulation", "aspen plus", "chemcad", "comsol multiphysics", "cfd",
    "reaction engineering", "process optimization", "catalysis", "thermodynamics",
    "process safety", "biochemical engineering", "nanotechnology", "material science",
    "petrochemical processes",

    # Machine Learning Engineer
    "python", "tensorflow", "pytorch", "scikit-learn", "keras", "nlp", "opencv",
    "feature engineering", "hyperparameter tuning", "cloud deployment", "mlops",
    "data preprocessing", "model evaluation", "transfer learning", "unsupervised learning",
    "supervised learning", "deep learning", "computer vision", "recommendation systems",
    "recurrent neural networks", "transformer models", "data augmentation","numpy","pandas","neural networks",

    # Mining Engineering
    "mining operations", "surface mining", "underground mining", "geology",
    "mine safety", "ore processing", "mine planning", "surveying", "rock mechanics",
    "explosives handling", "mine ventilation", "mining software", "environmental regulations",
    "mineral exploration",

    # App Developer
    "ios development", "android development", "flutter", "react native", "swift",
    "kotlin", "java", "dart", "ui/ux design", "firebase", "graphql", "api integration",
    "mobile testing", "app store optimization", "sdk integration", "json", "xcode",
    "android studio", "mobile performance optimization",

    # Architect
    "building design", "autocad", "revit", "bim", "3d modeling", "sketchup",
    "environmental design", "sustainable architecture", "construction management",
    "urban planning", "zoning laws", "blueprint creation", "material selection",
    "structural design", "space planning", "hvac integration", "lighting design",
    "interior design", "landscape design",

    # Biomedical Engineering
    "biomaterials", "medical imaging", "signal processing", "biomechanics",
    "lab instrumentation", "biomedical equipment maintenance", "3d printing in healthcare",
    "data analysis for healthcare", "clinical engineering",

    # Industrial Engineering
    "supply chain management", "lean manufacturing", "six sigma", "operations research",
    "time and motion studies", "quality assurance", "ergonomics", "industrial safety",
    "manufacturing optimization", "logistics",

    # Aerospace Engineering
    "aircraft design", "aerodynamics", "computational fluid dynamics (cfd)",
    "propulsion systems", "structural analysis", "avionics", "flight mechanics",
    "unmanned aerial vehicles (uavs)", "space systems", "orbital mechanics",

    # Environmental Engineering
    "environmental impact assessment", "sustainable design", "waste management",
    "air quality monitoring", "water treatment", "renewable energy systems",
    "environmental modeling", "ecological restoration",

    # Business Analyst
    "requirements gathering", "business process modeling", "business process reengineering",
    "ms excel", "ms powerpoint", "sql", "data visualization", "tableau", "power bi",
    "stakeholder management", "financial analysis", "project management", "user stories",
    "use case diagrams", "agile methodologies", "scrum", "kanban", "gap analysis",
    "change management", "sap", "business intelligence", "problem-solving",

    # Data Analyst
    "data cleaning", "data wrangling", "data visualization", "sql", "python",
    "r programming", "power bi", "tableau", "google analytics", "statistical analysis",
    "machine learning", "big data", "excel", "pivot tables", "dashboards", "etl processes",
    "data storytelling", "hadoop", "spark", "sas", "matplotlib", "seaborn",
    "time-series analysis", "predictive analytics", "decision trees",
]

import json
def clean_text(text):
    # Remove unwanted text patterns
    cleaned_text = re.sub(r'\*\*', '', text)  # Remove double asterisks
    cleaned_text = re.sub(r'I made the following changes:.*Please note.*$', '', cleaned_text, flags=re.DOTALL)
    return cleaned_text.strip()


# def clean_text(text):
#     """
#     Sanitize and clean text for use in prompts.
#     """
#     return text.replace("\n", " ").replace("\r", " ").strip()


# Helper function to generate updated resume text using an LLM model (e.g., via Ollama)
def generate_updated_resume(resume_text, suggestions):

    # resume_text = clean_text(resume_text)
    # suggestions = clean_text(suggestions)

    prompt = f"""
    Here is the current resume:
    {resume_text}

    Suggestions for improvement:
    {suggestions}

    Based on these suggestions, please generate an updated version of the resume. Ensure it incorporates the improvements while maintaining a professional tone and structure.Ensure proper formatting of the updated resume version according to various sections
    """

    # prompt = f"""
    # Here is the current resume:
    # {resume_text}

    # Suggestions for improvement:
    # {suggestions}

    # this is just for testing purpose.Return hello if you can read my data.
    # """

    try:
        process = subprocess.Popen(
            ['ollama', 'run', 'llama3.2'],  # Adjust this if you're using a different model
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True # Ensure proper encoding is used,
            #encoding='utf-8'
            
            
        )
           
        stdout, stderr = process.communicate(input=prompt)

        if stderr:
            raise Exception(f"Error generating updated resume: {stderr}")

        # return stdout.strip()
        return clean_text(stdout)

    except Exception as e:
        raise Exception(f"An error occurred while generating the updated resume: {str(e)}")

# Helper function to generate PDF from text
def generate_pdf(updated_resume_text, filename='updated_resume.pdf'):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Set font for title
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(200, 10, txt="Updated Resume", ln=True, align='C')

    # Set font for body
    pdf.set_font('Arial', '', 12)

    # Add the updated resume text
    pdf.multi_cell(0, 10, updated_resume_text)

    static_folder = 'static'
    if not os.path.exists(static_folder):
        os.makedirs(static_folder)

    # Save PDF in the static folder
    pdf_file_path = os.path.join(static_folder, filename)
    pdf.output(pdf_file_path)

    return pdf_file_path

    # Output the PDF to a file
    # pdf.output(filename)
    # return filename

# API route to handle resume update request
@app.route('/generate_updated_resume', methods=['POST'])
def generate_updated_resume_api():
    try:
        if not request.is_json:
            return jsonify({"error": "Invalid content type, expected application/json"}), 415

        data = request.get_json()
        resume_text = data.get("resume_text")
        suggestions = data.get("suggestions")

        if not resume_text or not suggestions:
            return jsonify({"error": "Missing required fields"}), 400

        # Step 1: Generate the updated resume text
        updated_resume = generate_updated_resume(resume_text, suggestions)

        # Step 2: Generate PDF from the updated resume text
        pdf_file_path=generate_pdf(updated_resume)
        pdf_url = f"/static/{os.path.basename(pdf_file_path)}"

        return jsonify({"message": "Updated resume generated successfully", "pdf_url": pdf_url})

        # Step 3: Return the path of the generated PDF
        # return jsonify({"message": "Updated resume generated successfully", "pdf_url": f"/static/{os.path.basename(pdf_file_path)}"})
       # return jsonify({"message": "Updated resume generated successfully", "pdf_file": "updated_resume.pdf"})

    except Exception as e:
        return jsonify({"error": f"An error occurred: {str(e)}"}), 500

# Serve static files
@app.route('/static/<path:filename>')
def serve_static_file(filename):
    return send_from_directory('static', filename)


@app.route('/generate_suggestions', methods=['POST'])
def generate_suggestions():
    try:
        # Ensure the request contains JSON data
        if not request.is_json:
            return jsonify({"error": "Invalid content type, expected application/json"}), 415

        # Parse the incoming JSON data
        data = request.get_json()

        resume_details = data.get("resume_details")
        job_description = data.get("job_description")
        current_rating = data.get("current_rating")
        skills_required = data.get("skills_required")  # Collecting skills_required from the JSON

        if not resume_details or not job_description or not current_rating or not skills_required:
            return jsonify({"error": "Missing required fields"}), 400

        # Construct the prompt for the model
        prompt = f"""
        I am evaluating a resume for a job position. Given the following information:

        - **Resume Details:** {resume_details}
        - **Job Description:** {job_description}
        - **Skills Required:** {skills_required}
        - **Current Rating:** {current_rating}

        Please analyze the resume and job description. Based on the current rating, provide suggestions for improving the resume to better match the job requirements, focusing on:
        1. Areas where the resume can be enhanced to better showcase the required skills.
        2. Any gaps between the resume's current content and the skills required for the job.
        3. How to improve the overall presentation of the resume for this position.

        Limit your suggestions to only 2-3 concise sentences, making sure your suggestions are actionable and aligned with industry standards.
        """

        # Use subprocess to run the Ollama command
        process = subprocess.Popen(
            ['ollama', 'run', 'llama3.2'],  # Command to run Ollama with the model
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        # Send the prompt and read the output
        stdout, stderr = process.communicate(input=prompt)

        if stderr:
            return jsonify({"error": f"Error: {stderr}"}), 500

        if not stdout:
            return jsonify({"error": "Failed to generate suggestions"}), 500

        # Return the suggestions from the model
        return jsonify({"suggestions": stdout.strip()})

    except Exception as e:
        return jsonify({"error": f"An unexpected error occurred: {str(e)}"}), 500





@app.route('/upload', methods=['POST'])
def upload_resume():
    # Retrieve form data
    name = request.form.get('name')
    position = request.form.get('position')
    job_description = request.form.get('jobDescription')
    skills_required = request.form.get('skillsRequired')
    resume_file = request.files['resume']
    
    # Process the resume file (e.g., extract skills, branch, etc.)
    resume_text = read_resume(resume_file)
    processed_text = preprocess_text(resume_text)
    processed_skills=preprocess_text(skills_required)
    processed_description=preprocess_text(job_description)
    #extracted_skills = extract_skills_from_resume(processed_text, processed_skills)
    extracted_skills = extract_skills_from_resume(processed_text, all_skills)
    branch = extract_branch(processed_text)

    skill_set_embedding = get_embedding(word2vec_model_skill_set, processed_skills.split())
    description_embedding = get_embedding(word2vec_model_description, processed_description.split())
    extracted_skills_embedding = get_embedding(word2vec_model_extracted_skills, extracted_skills)
    branch_embedding = get_embedding(word2vec_model_extracted_branch, [branch])
    
    skill_weight = 2.0  # Adjust skill importance
    scalled_extracted_embeddings=skill_weight*extracted_skills_embedding
    combined_embedding = np.hstack([
        skill_set_embedding,
        description_embedding,
        scalled_extracted_embeddings,
        branch_embedding
    ])

    from tensorflow.keras.models import load_model
    from tensorflow.keras.layers import LeakyReLU
    from tensorflow.keras.optimizers import Adam

    # model = load_model('ann_model625.h5', custom_objects={'LeakyReLU': LeakyReLU})
    # predicted_score = model.predict(combined_embedding)[0]
    # # Return the processed data as a response
    # combined_embedding = combined_embedding.reshape(1, 1200).astype(np.float32)  # Reshape for a single batch
    try:
        combined_embedding = combined_embedding.reshape(1, -1)
        combined_embedding = scaler.transform(combined_embedding)
        #combined_embedding = combined_embedding.astype(np.float32)
        combined_embedding = np.array(combined_embedding)  # Ensure correct input shape
        #model = load_model('ann_model625.h5', custom_objects={'LeakyReLU': LeakyReLU})
        # model = load_model('ann_model625_2.h5')
        model = load_model('ann_model1100.h5')
        model.compile(optimizer=Adam(), loss='mean_squared_error', metrics=['mae'])
        predicted_score = model.predict(combined_embedding)[0][0]
        predicted_score = float(predicted_score)  # Convert to float if necessary
        real_score = predicted_score * 1.0
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    


    response = {
        #"name": name,
        #"position": position,
        "extracted_skills": extracted_skills,
        "branch": branch,
        #"score":predicted_score.tolist(),
        "score":real_score,
        "combined matric":combined_embedding.shape,
        "resume_text":resume_text
        #"test":processed_text,
        #"processed_skills":processed_skills
    }
    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True)
