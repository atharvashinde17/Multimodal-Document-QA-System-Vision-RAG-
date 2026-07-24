import ollama
import os
import sqlite3
import re
import io
import contextlib
import shutil
import chromadb
import fitz  
import cv2            # OpenCV for image enhancement
import numpy as np    # Numpy for OpenCV math
from PIL import Image # Pillow for handling direct photo uploads
from chromadb import Documents, EmbeddingFunction, Embeddings
from pdf2image import convert_from_path

# --- CONFIGURATION ---
VISION_MODEL = "qwen2.5vl:3b"       
EMBEDDING_MODEL = "nomic-embed-text" 
active_collection = None 

# --- 1. CORE TOOLS & SETUP ---
class CustomOllamaEmbedder(EmbeddingFunction):
    def __init__(self, model_name: str):
        self.model_name = model_name
    def __call__(self, input: Documents) -> Embeddings:
        response = ollama.embed(model=self.model_name, input=input, options={'num_gpu': 99})
        return response['embeddings']

local_ef = CustomOllamaEmbedder(model_name=EMBEDDING_MODEL)

def setup_master_db():
    conn = sqlite3.connect("master_library.db")
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS library (
            book_name TEXT UNIQUE,
            db_path TEXT
        )
    ''')
    conn.commit()
    return conn

def stream_ollama(messages, temp=0.7):
    # UPGRADE: Added temperature control for diversity
    response = ollama.chat(model=VISION_MODEL, messages=messages, stream=True, options={'num_gpu': 99, 'temperature': temp})
    full_text = ""
    for chunk in response:
        word = chunk['message']['content']
        print(word, end='', flush=True)
        full_text += word
    print() 
    return full_text

def run_python_calculator(ai_response, messages_context, attempt=1, max_attempts=3):
    match = re.search(r'```python(.*?)```', ai_response, re.DOTALL)
    if not match: return " Error: AI did not write a valid Python code block."
        
    python_code = match.group(1).strip()
    print(f"\n[CALCULATOR] Executing Python Code (Attempt {attempt}/{max_attempts})...")
    
    output_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(output_buffer): exec(python_code, {}) 
        result = output_buffer.getvalue().strip()
        return f"\n [CALCULATOR RESULT] The exact answer is: {result}"
    except Exception as e:
        error_msg = str(e)
        print(f" [CALCULATOR ERROR] Code failed: {error_msg}")
        if attempt < max_attempts:
            print("[SELF-HEALING] Asking AI to fix the code...")
            fix_prompt = f"Your previous Python code failed with this error:\n{error_msg}\nRewrite the Python code to fix this error. Wrap your answer in ```python blocks. Only output the fixed code."
            temp_messages = messages_context + [{'role': 'user', 'content': fix_prompt}]
            # UPGRADE: Math fixing should have 0.0 temperature for logic stability
            fix_response = ollama.chat(model=VISION_MODEL, messages=temp_messages, options={'num_gpu': 99, 'temperature': 0.0})
            return run_python_calculator(fix_response['message']['content'], temp_messages, attempt + 1, max_attempts)
        else:
            return f" [CALCULATOR FATAL ERROR] AI failed after {max_attempts} attempts."
# --- UPGRADE: OPENCV ENHANCER ---
def enhance_image_for_ai(image_path):
    """Uses OpenCV to clean up shadows, boost contrast, and sharpen text."""
    print("  -> Enhancing image quality with OpenCV...")
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return 
        
    # 1. Remove shadows (Background division)
    dilated_img = cv2.dilate(img, np.ones((7,7), np.uint8))
    bg_img = cv2.medianBlur(dilated_img, 21)
    diff_img = 255 - cv2.absdiff(img, bg_img)
    norm_img = cv2.normalize(diff_img, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
    
    # 2. Boost Contrast (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    final_img = clahe.apply(norm_img)
    
    cv2.imwrite(image_path, final_img)

# --- 2. VISION-FIRST INGESTION ---
def ingest_document(file_path):
    global active_collection
    print(f"\n[INGESTION] Processing '{file_path}'...")
    
    ext = file_path.lower().split('.')[-1]
    pages_to_process = []
    
    # Handle PDFs
    if ext == 'pdf':
        pdf_document = fitz.open(file_path)
        pages_images = convert_from_path(file_path, dpi=200)
        for i, page_img in enumerate(pages_images):
            raw_text = pdf_document[i].get_text().strip()
            pages_to_process.append((i+1, page_img, raw_text))
        pdf_document.close()
    # Handle Direct Photos
    elif ext in ['jpg', 'jpeg', 'png']:
        img = Image.open(file_path)
        pages_to_process.append((1, img, "--- DIRECT PHOTO UPLOAD ---"))
    else:
        print(" Unsupported file format.")
        return

    for page_num, page_img, raw_text in pages_to_process:
        page_id = f"page_{page_num}"
        image_path = f"temp_{page_id}.jpg"
        
        if page_img.mode != 'RGB': page_img = page_img.convert('RGB')
        page_img.save(image_path, 'JPEG')
        
        # Pass the saved image through OpenCV before giving it to the AI
        enhance_image_for_ai(image_path)
        
        existing = active_collection.get(ids=[page_id])
        if existing['ids']:
            print(f"  -> Page {page_num} already in database. Skipping.")
            continue
            
        print(f"  -> AI is analyzing Page {page_num} for the search index...")
        index_prompt = "Describe everything on this page in detail. Include text, formulas, diagrams, and headings."
        try:
            
            response = ollama.chat(
                model=VISION_MODEL,
                messages=[{'role': 'user', 'content': index_prompt, 'images': [image_path]}],
                options={'num_gpu': 99}  
            )
            visual_description = response['message']['content']
            hybrid_content = f"--- EXACT RAW TEXT ---\n{raw_text}\n\n--- AI VISUAL DESCRIPTION ---\n{visual_description}"
            
            active_collection.add(
                documents=[hybrid_content],
                metadatas=[{"image_path": image_path}],
                ids=[page_id]
            )
        except Exception as e:
            print(f" Error analyzing page {page_num}: {e}")

    print("[INGESTION] Document fully indexed and ready for questions!\n")

# --- 3. THE TRAFFIC COP ---
def traffic_cop(question):
    print("[TRAFFIC COP] Analyzing intent...")
    prompt = f"""
    Analyze this user question: "{question}"
    Categorize it into EXACTLY ONE of these three categories:
    1. MATH - If it requires solving an equation, physics problem, or calculation.
    2. SUMMARY - If it asks for an overview, summary, or main ideas of the whole document.
    3. FACTUAL - If it asks for a specific fact, definition, or detail found on a specific page.
    
    Reply ONLY with the category word.
    """
    try:
        response = ollama.chat(model=VISION_MODEL, messages=[{'role': 'user', 'content': prompt}], options={'num_gpu': 99})
        intent = response['message']['content'].strip().upper()
    except:
        return "FACTUAL"
    
    if intent not in ["MATH", "SUMMARY", "FACTUAL"]: intent = "FACTUAL" 
    print(f"[TRAFFIC COP] Intent detected: {intent}")
    return intent

# --- THE BOUNCER ---
def topic_bouncer(question, document_text):
    print("[BOUNCER] Verifying topic match before generating...")
    prompt = f"""
    Analyze the following document text and the user's request.

    Document Text:
    {document_text}

    User Request: {question}

    Task: Does the Document Text contain the specific topic, concept, or information requested by the user? 
    If the user asks for a topic like "letter writing" and the text is about something completely different like "frogs", the answer is NO.
    
    Reply ONLY with the exact word YES or NO.
    """
    try:
        # Strict 0.0 temperature so it doesn't try to get creative
        response = ollama.chat(model=VISION_MODEL, messages=[{'role': 'user', 'content': prompt}], options={'num_gpu': 99, 'temperature': 0.0})
        decision = response['message']['content'].strip().upper()
        return "YES" in decision
    except:
        return True # Default to letting it through if there's a weird connection error


# --- 4. SEARCH AND FINAL ASSEMBLY ---
def answer_question(question, chat_history):
    global active_collection
    intent = traffic_cop(question)
    
    if intent == "SUMMARY":
        print("[WORKFLOW] Generating full document summary...")
        all_docs = active_collection.get()['documents']
        if not all_docs: return print(" Database is empty.")
            
        full_text = "\n".join(all_docs)
        
        system_prompt = f"""You are a strict assistant. Answer the user's question ONLY using the content provided below. 
        If the answer is not explicitly contained in the content, you MUST reply exactly with: "The answer isn't available in the document." 
        Do NOT use outside knowledge. Do NOT recycle topics from previous conversation history.
        
        Content:
        {full_text}
        """
        
        # UPGRADE: Isolated system rules from the chat history
        temp_messages = [{'role': 'system', 'content': system_prompt}] + chat_history + [{'role': 'user', 'content': f"Latest Question: {question}"}]
        print("\n=== FINAL ANSWER ===")
        final_text = stream_ollama(temp_messages, temp=0.7)
        
    elif intent in ["FACTUAL", "MATH"]:
        print("[WORKFLOW] Searching offline database...")
        results = active_collection.query(query_texts=[question], n_results=1)
        if not results['ids'][0]: return print(" No relevant pages found.")
            
        best_id = results['ids'][0][0] 
        retrieved_text = results['documents'][0][0] # Grab the actual text ChromaDB found
        
        # --- NEW: RUN THE BOUNCER ---
        if intent == "FACTUAL":
            is_relevant = topic_bouncer(question, retrieved_text)
            if not is_relevant:
                final_text = "The answer isn't available in the document."
                print("\n=== FINAL ANSWER ===")
                print(final_text)
                chat_history.append({'role': 'user', 'content': question})
                chat_history.append({'role': 'assistant', 'content': final_text})
                return # Abort here. Do not pass go. Do not generate questions.
        # ----------------------------

        try: target_page_num = int(best_id.split('_')[1])
        except: target_page_num = 1
            
        image_paths = []
        for p in [target_page_num - 1, target_page_num, target_page_num + 1]:
            if p < 1: continue
            doc = active_collection.get(ids=[f"page_{p}"])
            if doc['metadatas'] and len(doc['metadatas']) > 0:
                image_paths.append(doc['metadatas'][0]['image_path'])
                
        print(f"[WORKFLOW] Loading context from {len(image_paths)} contiguous pages...")

        if intent == "MATH":
            system_prompt = f"""You are a strict math and physics expert. Look at the provided document pages.
            To answer the user's latest question, you MUST write a Python script to calculate the exact answer.
            
            RULES:
            1. Extract the exact numbers and formulas ONLY from the provided images.
            2. Write a Python script to perform the calculation.
            3. You MUST use the `print()` function at the end of your script to print the final numerical answer.
            4. Wrap your code inside ```python and ``` blocks.
            5. Do NOT calculate the answer yourself. Let the code do it.
            6. CRITICAL: If the required numbers, formulas, or context to solve the problem are NOT visible in the provided pages, reply exactly with "The answer isn't available in the document." and do NOT write any code.
            7. Do NOT incorporate past conversation topics. Focus ONLY on the Latest Question.
            """
            temp_messages = [{'role': 'system', 'content': system_prompt}] + chat_history + [{'role': 'user', 'content': f"Latest Question: {question}", 'images': image_paths}]
            print("\n=== FINAL ANSWER ===")
            ai_text = stream_ollama(temp_messages, temp=0.0) # Math requires strict 0.0 temp
            
        else:
            system_prompt = f"""You are a strict QA assistant. Your ONLY source of truth is the provided document.
            
            CRITICAL RULES:
            1. Topic Match: First, verify if the specific topic requested by the user (e.g., 'letter writing') actually exists in the provided text.
            2. Missing Topic = Refusal: If the requested topic, concept, or answer is NOT explicitly present in the text, you MUST stop and reply EXACTLY with: "The answer isn't available in the document."
            3. No Twisting: Do NOT bend or adapt the text to fit the user's prompt. If they ask for exam questions about X, and the text is about Y, refuse.
            4. No Outside Knowledge: Use ONLY the provided text.
            5. No Memory: Ignore previous conversation topics.
            """
            temp_messages = [{'role': 'system', 'content': system_prompt}] + chat_history + [{'role': 'user', 'content': f"Latest Question: {question}", 'images': image_paths}]
            print("\n=== FINAL ANSWER ===")
            ai_text = stream_ollama(temp_messages, temp=0.7) # Factual allows 0.7 temp for diverse generation   
            
        if intent == "MATH":
            if "isn't available in the document" not in ai_text:
                math_result = run_python_calculator(ai_text, temp_messages)
                print(math_result)
                final_text = f"{ai_text}\n{math_result}"
            else:
                final_text = ai_text
        else:
            final_text = ai_text

    chat_history.append({'role': 'user', 'content': question})
    chat_history.append({'role': 'assistant', 'content': final_text})
# --- RUN THE LIBRARIAN UI ---
if __name__ == "__main__":
    conn = setup_master_db()
    cursor = conn.cursor()
    
    # FIX: Initialize ONE master client for the whole system
    chroma_client = chromadb.PersistentClient(path="./master_vector_db")
    
    while True:
        print("\n WELCOME TO THE EVERYTHING ENGINE ")
        print("1. Upload a New Book/Document/Photo")
        print("2. Chat with an Existing Book")
        print("3. Delete a Book (Free up space)")
        print("4. Exit")
        
        choice = input("\nSelect an option (1-4): ").strip()
        
        if choice == '1':
            file_path = input("\nEnter the exact file path: ").strip()
            file_path = file_path.replace('"', '').replace("'", "") 
            if not os.path.exists(file_path):
                print(" File not found.")
                continue
                
            book_name = input("Give this upload a name (e.g., 'Physics_101'): ").strip()
            # FIX: Create a safe, unique name for the Chroma collection
            safe_collection_name = book_name.replace(' ', '_').replace('-', '_').lower()
            
            try:
                cursor.execute("INSERT INTO library (book_name, db_path) VALUES (?, ?)", (book_name, safe_collection_name))
                conn.commit()
            except sqlite3.IntegrityError:
                print(" A book with that name already exists in your library!")
                continue
                
            # FIX: Create a unique collection just for this book
            active_collection = chroma_client.get_or_create_collection(name=safe_collection_name, embedding_function=local_ef)
            
            success = ingest_document(file_path)
            if success is not False:
                print(f"\n✅ '{book_name}' has been added to your library.")
            
        elif choice == '2':
            cursor.execute("SELECT book_name, db_path FROM library")
            books = cursor.fetchall()
            if not books:
                print(" Your library is empty.")
                continue
                
            print("\n📖 YOUR LIBRARY:")
            for i, (name, coll_name) in enumerate(books): print(f"{i + 1}. {name}")
                
            try:
                book_choice = int(input("\nEnter the number to chat with: ")) - 1
                if 0 <= book_choice < len(books):
                    selected_name, selected_coll_name = books[book_choice]
                    print(f"\nLoading '{selected_name}'...")
                    
                    # FIX: Load ONLY the specific collection for this book
                    active_collection = chroma_client.get_collection(name=selected_coll_name, embedding_function=local_ef)
                    current_chat_history = [] 
                    
                    while True:
                        user_q = input(f"\nAsk '{selected_name}' a question (or type 'back' to return): ")
                        if user_q.lower() in ['back', 'quit', 'exit']: break
                        answer_question(user_q, current_chat_history)
                else: print(" Invalid selection.")
            except ValueError: print(" Please enter a valid number.")
                
        elif choice == '3':
            cursor.execute("SELECT book_name, db_path FROM library")
            books = cursor.fetchall()
            if not books:
                print(" Your library is already empty.")
                continue
                
            print("\n🗑️ DELETE A BOOK:")
            for i, (name, coll_name) in enumerate(books): print(f"{i + 1}. {name}")
                
            try:
                del_choice = int(input("\nEnter the number to DELETE: ")) - 1
                if 0 <= del_choice < len(books):
                    del_name, del_coll_name = books[del_choice]
                    
                    # FIX: Safely delete the collection from the master database
                    try:
                        chroma_client.delete_collection(name=del_coll_name)
                    except Exception as e:
                        print(f" Note: Chroma collection already removed or missing.")
                        
                    cursor.execute("DELETE FROM library WHERE book_name = ?", (del_name,))
                    conn.commit()
                    active_collection = None
                    print(f" Successfully deleted '{del_name}'.")
                else: print(" Invalid selection.")
            except ValueError: print(" Please enter a valid number.")
                
        elif choice == '4':
            print("Shutting down the Everything Engine. Goodbye!")
            break
        else:
            print(" Invalid option. Please select 1, 2, 3, or 4.")