# StudyMate: AI-Powered PDF-Based Q&A System for Students

## Overview

StudyMate is an AI-powered academic assistant that enables students to interact with their study materials—such as textbooks, lecture notes, and research papers—in a conversational, question-answering format. Instead of passively reading large PDF documents or relying on manual searches for specific information, users can simply upload one or more PDFs and ask natural-language questions. StudyMate responds with direct, well-contextualized answers, referenced from the source content.

## Features

- **Conversational Q&A from Academic PDFs**: Ask natural-language questions and receive contextual answers grounded in your uploaded study materials.
- **Accurate Text Extraction and Preprocessing**: Efficiently extracts and chunks content from multiple PDFs using PyMuPDF for high-quality downstream processing.
- **Semantic Search Using FAISS and Embeddings**: Retrieves the most relevant text chunks using SentenceTransformers and FAISS for precise question matching.
- **LLM-Based Answer Generation**: Uses IBM Watsonx's Mixtral-8x7B-Instruct model to generate informative, grounded answers from retrieved content.
- **User-Friendly Local Interface**: Provides an intuitive Streamlit-based frontend for seamless document upload, question input, and result visualization.

## Installation

### Prerequisites

- Python 3.8 or higher
- IBM Watsonx API credentials

### Setup

1. Clone the repository or download the source code
2. Run the setup script:

   **Windows**:
   ```
   run.bat
   ```

   **Linux/Mac**:
   ```
   chmod +x run.sh
   ./run.sh
   ```

3. Configure your IBM Watsonx API credentials in the `.env` file

## Usage

1. Start the application:
   ```
   streamlit run app/app.py
   ```

2. Upload one or more PDF documents
3. Build the index from the uploaded PDFs
4. Ask questions about the content of your PDFs

## Technologies Used

- **Python**: Core programming language
- **Streamlit**: Web interface framework
- **IBM Watsonx**: LLM provider using Mixtral-8x7B-Instruct model
- **PyMuPDF**: PDF processing library
- **SentenceTransformers**: Text embedding generation
- **FAISS**: Vector similarity search

## Environment Variables

Create a `.env` file in the project root with the following variables:

```
IBM_WATSONX_API_KEY=your_api_key_here
IBM_WATSONX_PROJECT_ID=your_project_id_here
IBM_WATSONX_URL=your_watsonx_url_here
```

## License

MIT