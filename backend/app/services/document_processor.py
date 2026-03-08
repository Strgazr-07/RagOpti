"""
Document Processing Service
Handles parsing and chunking of uploaded documents
"""

import os
import hashlib
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import re


@dataclass
class DocumentChunk:
    content: str
    metadata: Dict[str, Any]
    chunk_id: str
    doc_id: str


class DocumentProcessor:
    """Process and chunk documents for RAG indexing"""
    
    SUPPORTED_EXTENSIONS = {'.txt', '.pdf', '.md', '.docx', '.doc', '.csv', '.json'}
    
    def __init__(self):
        self.processed_docs: Dict[str, List[DocumentChunk]] = {}
    
    async def process_document(
        self,
        content: bytes,
        filename: str,
        session_id: str
    ) -> Dict[str, Any]:
        """Process a single document and return metadata"""
        
        doc_id = self._generate_doc_id(content, filename)
        extension = os.path.splitext(filename)[1].lower()
        
        # Extract text based on file type
        text_content = await self._extract_text(content, extension)
        
        # Generate document info
        doc_info = {
            "doc_id": doc_id,
            "filename": filename,
            "extension": extension,
            "size_bytes": len(content),
            "char_count": len(text_content),
            "session_id": session_id,
            "content": text_content
        }
        
        return doc_info
    
    async def _extract_text(self, content: bytes, extension: str) -> str:
        """Extract text from different file formats"""
        
        if extension in ['.txt', '.md']:
            return content.decode('utf-8', errors='ignore')
        
        elif extension == '.pdf':
            return await self._extract_pdf_text(content)
        
        elif extension in ['.docx', '.doc']:
            return await self._extract_docx_text(content)
        
        elif extension == '.csv':
            return content.decode('utf-8', errors='ignore')
        
        elif extension == '.json':
            return content.decode('utf-8', errors='ignore')
        
        else:
            # Try to decode as text
            return content.decode('utf-8', errors='ignore')
    
    async def _extract_pdf_text(self, content: bytes) -> str:
        """Extract text from PDF using pdfplumber (better extraction)"""
        try:
            import pdfplumber
            import io
            
            text_parts = []
            
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                for i, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        # Clean the extracted text
                        cleaned = self._clean_pdf_text(page_text)
                        if cleaned.strip() and len(cleaned.strip()) > 20:
                            text_parts.append(cleaned)
            
            full_text = "\n\n".join(text_parts)
            
            # If pdfplumber fails, try pypdf as fallback
            if len(full_text.strip()) < 100:
                return await self._extract_pdf_text_fallback(content)
            
            print(f"PDF extracted: {len(full_text)} characters from {len(text_parts)} pages")
            return full_text
            
        except ImportError:
            return await self._extract_pdf_text_fallback(content)
        except Exception as e:
            print(f"pdfplumber error: {e}, trying fallback...")
            return await self._extract_pdf_text_fallback(content)
    
    async def _extract_pdf_text_fallback(self, content: bytes) -> str:
        """Fallback PDF extraction using pypdf"""
        try:
            import pypdf
            import io
            
            pdf_reader = pypdf.PdfReader(io.BytesIO(content))
            text_parts = []
            
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    cleaned = self._clean_pdf_text(page_text)
                    if cleaned.strip():
                        text_parts.append(cleaned)
            
            return "\n\n".join(text_parts)
        except Exception as e:
            return f"Error extracting PDF: {str(e)}"
    
    def _clean_pdf_text(self, text: str) -> str:
        """Clean extracted PDF text by removing metadata and noise"""
        if not text:
            return ""
        
        # Remove common PDF metadata patterns
        patterns_to_remove = [
            r'%PDF-[\d\.]+',  # PDF version marker
            r'/Title\s*\([^)]*\)',  # Title metadata
            r'/Author\s*\([^)]*\)',  # Author metadata
            r'/Creator\s*\([^)]*\)',  # Creator metadata
            r'/Producer\s*\([^)]*\)',  # Producer metadata
            r'/CreationDate\s*\([^)]*\)',  # Creation date
            r'/ModDate\s*\([^)]*\)',  # Modification date
            r'/Keywords\s*\([^)]*\)',  # Keywords
            r'/Subject\s*\([^)]*\)',  # Subject
            r'<<[^>]*>>',  # PDF dictionary objects
            r'\d+\s+\d+\s+obj',  # PDF object markers
            r'endobj',  # End object markers
            r'stream\s*$',  # Stream markers
            r'^endstream',  # End stream markers
            r'xref',  # Cross-reference markers
            r'trailer',  # Trailer markers
            r'startxref',  # Start xref
            r'%%EOF',  # End of file marker
        ]
        
        cleaned = text
        for pattern in patterns_to_remove:
            cleaned = re.sub(pattern, '', cleaned, flags=re.MULTILINE | re.IGNORECASE)
        
        # Remove excessive whitespace
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        cleaned = re.sub(r' {2,}', ' ', cleaned)
        
        # Remove lines that are just numbers (page numbers, references)
        lines = cleaned.split('\n')
        filtered_lines = [line for line in lines if not re.match(r'^\s*\d+\s*$', line)]
        
        return '\n'.join(filtered_lines).strip()
    
    async def _extract_docx_text(self, content: bytes) -> str:
        """Extract text from DOCX"""
        try:
            import docx
            import io
            
            doc = docx.Document(io.BytesIO(content))
            text_parts = []
            
            for para in doc.paragraphs:
                text_parts.append(para.text)
            
            return "\n\n".join(text_parts)
        except ImportError:
            return content.decode('utf-8', errors='ignore')
        except Exception as e:
            return f"Error extracting DOCX: {str(e)}"
    
    def chunk_text(
        self,
        text: str,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        doc_id: str = ""
    ) -> List[DocumentChunk]:
        """Split text into chunks with overlap using word boundaries"""
        
        # Clean text
        text = self._clean_text(text)
        
        # Split into sentences first for better semantic chunking
        sentences = self._split_into_sentences(text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        chunk_index = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            # If adding this sentence exceeds chunk_size, save current chunk
            if current_length + sentence_length > chunk_size and current_chunk:
                chunk_content = ' '.join(current_chunk).strip()
                if chunk_content:
                    chunk = DocumentChunk(
                        content=chunk_content,
                        metadata={
                            "chunk_index": chunk_index,
                            "num_sentences": len(current_chunk),
                            "chunk_size": chunk_size
                        },
                        chunk_id=f"{doc_id}_chunk_{chunk_index}",
                        doc_id=doc_id
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                
                # Keep overlap by retaining some sentences
                overlap_chars = 0
                overlap_sentences = []
                for s in reversed(current_chunk):
                    if overlap_chars < chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_chars += len(s)
                    else:
                        break
                current_chunk = overlap_sentences
                current_length = overlap_chars
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        # Don't forget the last chunk
        if current_chunk:
            chunk_content = ' '.join(current_chunk).strip()
            if chunk_content:
                chunk = DocumentChunk(
                    content=chunk_content,
                    metadata={
                        "chunk_index": chunk_index,
                        "num_sentences": len(current_chunk),
                        "chunk_size": chunk_size
                    },
                    chunk_id=f"{doc_id}_chunk_{chunk_index}",
                    doc_id=doc_id
                )
                chunks.append(chunk)
        
        print(f"Created {len(chunks)} chunks from document {doc_id}")
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Split on sentence boundaries
        sentence_pattern = r'(?<=[.!?])\s+'
        sentences = re.split(sentence_pattern, text)
        # Filter empty sentences and clean
        return [s.strip() for s in sentences if s.strip()]
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?;:\'"()-]', '', text)
        return text.strip()
    
    def _find_sentence_boundary(self, text: str) -> int:
        """Find the last sentence boundary in text"""
        sentence_enders = ['. ', '! ', '? ', '.\n', '!\n', '?\n']
        last_boundary = -1
        
        for ender in sentence_enders:
            pos = text.rfind(ender)
            if pos > last_boundary:
                last_boundary = pos + len(ender)
        
        return last_boundary
    
    def _generate_doc_id(self, content: bytes, filename: str) -> str:
        """Generate unique document ID"""
        hash_input = content + filename.encode()
        return hashlib.sha256(hash_input).hexdigest()[:16]
