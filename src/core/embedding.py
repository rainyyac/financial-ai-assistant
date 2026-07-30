import os
import re
import json
import pickle
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('intfloat/multilingual-e5-base')

def create_embedding_text(api_data):
    """
    Creates a structured text representation of an API configuration for embedding generation.

    The generated text combines the API's name, description, retrieval conditions,
    keywords, and example user queries into a single natural language passage.
    Common stock ticker symbols in example queries are replaced with a generic
    placeholder to reduce overfitting to specific company names and improve
    semantic retrieval.

    Args:
        api_data (dict): Parsed JSON object containing an API definition.

    Returns:
        str: Formatted text used as input for the embedding model.
    """
    name = api_data.get("name", "")
    desc = api_data.get("description", "")
    keywords = ", ".join(api_data.get("keywords", []))

    use_when = ", ".join(
        api_data.get("retrieval", {}).get("use_when", [])
    )

    examples = []
    tickers_to_remove = ["GARAN", "THYAO", "ASELS", "EREGL", "AKBNK", "SASA", "HEKTS", "KCHOL", "BIMAS", "FROTO", "SISE", "A1CAP", "ATAKP", "TABGD", "ENERY", "IMKBH", "TCELL", "EKDMR", "HEDEF"]
    
    for ex in api_data.get("examples", []):
        q = ex.get("user_query")
        if q:
            for ticker in tickers_to_remove:
                q = re.sub(rf'\b{ticker}\b', 'bir hisse', q, flags=re.IGNORECASE)
            examples.append(q)

    examples_text = "; ".join(examples)
    return f"""
    passage:

    API: {name}

    Purpose: {desc}

    Use when: {use_when}

    Keywords: {keywords}

    Example user requests: {examples_text}
    """.strip()

def get_embedding(text):
    """
    Generates a semantic embedding for the given text using the
    multilingual E5 embedding model.

    Args:
        text (str): Text to convert into a vector representation.

    Returns:
        numpy.ndarray: Dense embedding vector representing the semantic
        meaning of the input text.
    """
    return model.encode(text)

def process_all_data_and_save(root_folder, output_file):
    """
    Processes all API definition files in the specified directory and stores
    their embeddings for later similarity search.

    The function recursively scans the root folder for JSON files, generates
    an embedding for each API description, stores the original metadata together
    with its embedding, writes a debug log containing the generated embedding
    texts, and serializes the complete dataset into a Pickle file.

    Args:
        root_folder (str): Directory containing the API definition JSON files.
        output_file (str): Destination path of the generated Pickle database.

    Returns:
        None
    """
    processed = []

    for root, dirs, files in os.walk(root_folder):
        for file in files:
            if file.endswith(".json"):
                file_path = os.path.join(root, file)

                with open(file_path, 'r', encoding='utf-8') as f:
                    try:
                        api_data = json.load(f)
                        embedding_text = create_embedding_text(api_data)
                        vector = get_embedding(embedding_text)
                        processed.append({
                            "endpoint": api_data.get("endpoint"),
                            "name": api_data.get("name"),
                            "embedding_text": embedding_text,
                            "vector": vector,
                            "raw_json": api_data
                        })
                        print(f"Processed: {api_data.get('name')} (Path: {file_path})")
                    except json.JSONDecodeError:
                        print(f"Error: {file_path} is not a valid JSON file.")
                        
    debug_embedding_text = []
    for item in processed:
        debug_embedding_text.append({
            "api_name": item["name"],
            "generated_embedding_text": item["embedding_text"]
        })
    
    output_dir = os.path.dirname(output_file)
    log_file_path = os.path.join(output_dir, "embedding_text_logs.json")
    
    with open(log_file_path, "w", encoding="utf-8") as f:
        json.dump(debug_embedding_text, f, ensure_ascii=False, indent=4)
        
    print(f"Debugging için '{log_file_path}' oluşturuldu.")                    

    with open(output_file, 'wb') as f:
        pickle.dump(processed, f)
    print(f"\n{len(processed)} API configurations have been saved to '{output_file}'.")