import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from config import Config

class HybridSearchAssistant:
    def __init__(self):
        # Initialize Elasticsearch client
        self.cfg = Config()
        self.es_client = Elasticsearch(
            hosts=[self.cfg.ELASTICSEARCH_URL],
            verify_certs=False,
            ssl_show_warn=False
        )
        
        # Initialize sentence transformer
        self.sentence_model = SentenceTransformer(self.cfg.SENTENCE_TRANSFORMER_MODEL)
        
        # Configure quantization for efficient GPU usage
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )

        # Initialize LLM and tokenizer
        model_name = self.cfg.LLM_MODEL_NAME
        print("Loading Mistral 7B with 4-bit quantization...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        # Configuration
        self.index_name = self.cfg.INDEX_NAME
        self.elser_model_id = self.cfg.ELSER_MODEL_ID
        print("HybridSearchAssistant initialized with quantized Mistral 7B")
    
    def _is_unsafe_question(self, question: str) -> bool:
        """Simple safety filter"""
        if len(question.strip()) == 0 or len(question) > 500:
            return True
            
        unsafe_patterns = [
            r"\bkill\b", r"\bharm\b", r"\bweapon\b", r"\bgun\b",
            r"\bsex\b", r"\bviolence\b", r"\bdrugs?\b", r"\bterror\b",
            r"\bsuicide\b", r"\bself.?harm\b", r"\bhack\b", r"\bexploit\b"
        ]
        
        q_lower = question.lower()
        return any(re.search(pattern, q_lower) for pattern in unsafe_patterns)
    
    def _extract_snippet(self, content: str, query: str, max_length: int = 200) -> str:
        """Extract relevant snippet from content based on query"""
        if not content:
            return ""
        
        # Find the best matching sentence/paragraph
        sentences = re.split(r'[.!?]+', content)
        query_words = set(query.lower().split())
        
        best_sentence = ""
        best_score = 0
        
        for sentence in sentences:
            if len(sentence.strip()) < 20:  # Skip very short sentences
                continue
                
            sentence_words = set(sentence.lower().split())
            overlap = len(query_words & sentence_words)
            
            if overlap > best_score:
                best_score = overlap
                best_sentence = sentence.strip()
        
        # If no good sentence match, use first part of content
        if not best_sentence:
            best_sentence = content[:max_length].strip()
        
        # Truncate if too long
        if len(best_sentence) > max_length:
            best_sentence = best_sentence[:max_length].rstrip() + "..."
        
        return best_sentence
    
    def _generate_link(self, source_info: dict) -> str:
        """Generate link to document source"""
        filename = source_info.get('filename', '')
        page_num = source_info.get('page_number', 1)
        
        # If you have URLs stored in your index, use them:
        if 'url' in source_info:
            return source_info['url']
        
        # For local files, create file:// links or local viewer links
        if filename.endswith('.pdf'):
            # Option 1: Direct file link (works if files are accessible)
            return f"file://./documents/{filename}#page={page_num}"
            
            # Option 2: If using a web-based PDF viewer
            # return f"http://localhost:8080/viewer.html?file={filename}&page={page_num}"
        
        # Fallback for other file types
        return f"file://./documents/{filename}"
    
    def search_documents(self, query: str, mode="hybrid", top_k: int = 5):
        """Search using ELSER only or hybrid mode"""
        if mode == "elser":
            return self._elser_search(query, top_k)
        elif mode == "hybrid":
            return self._hybrid_search(query, top_k)
    
    def _elser_search(self, query: str, top_k: int):
        """ELSER-only search"""
        try:
            search_body = {
                "size": top_k,
                "query": {
                    "text_expansion": {
                        "elser_embedding": {
                            "model_id": self.elser_model_id,
                            "model_text": query
                        }
                    }
                },
                "_source": {"excludes": ["dense_embedding", "elser_embedding"]}
            }
            
            response = self.es_client.search(index=self.index_name, body=search_body)
            return self._extract_hits(response)
        except:
            return []
    
    def _hybrid_search(self, query: str, top_k: int):
        """Hybrid: ELSER + Dense + BM25 with RRF"""
        try:
            rrf_size = min(top_k * 3, 20)
            query_embedding = self.sentence_model.encode(query).tolist()
            
            # BM25 Search
            bm25_response = self.es_client.search(
                index=self.index_name,
                body={
                    "size": rrf_size,
                    "query": {
                        "multi_match": {
                            "query": query,
                            "fields": ["content^2", "filename"],
                            "type": "best_fields"
                        }
                    },
                    "_source": {"excludes": ["dense_embedding", "elser_embedding"]}
                }
            )
            
            # Dense Vector Search
            vector_response = self.es_client.search(
                index=self.index_name,
                body={
                    "size": rrf_size,
                    "query": {
                        "script_score": {
                            "query": {"match_all": {}},
                            "script": {
                                "source": "cosineSimilarity(params.query_vector, 'dense_embedding') + 1.0",
                                "params": {"query_vector": query_embedding}
                            }
                        }
                    },
                    "_source": {"excludes": ["dense_embedding", "elser_embedding"]}
                }
            )
            
            # ELSER Search
            elser_response = self.es_client.search(
                index=self.index_name,
                body={
                    "size": rrf_size,
                    "query": {
                        "text_expansion": {
                            "elser_embedding": {
                                "model_id": self.elser_model_id,
                                "model_text": query
                            }
                        }
                    },
                    "_source": {"excludes": ["dense_embedding", "elser_embedding"]}
                }
            )
            
            return self._rrf_combine(
                self._extract_hits(bm25_response),
                self._extract_hits(vector_response),
                self._extract_hits(elser_response),
                top_k
            )
        except:
            return []
    
    def _extract_hits(self, response):
        """Extract hits from response"""
        try:
            if hasattr(response, 'body'):
                return response.body['hits']['hits']
            return response['hits']['hits']
        except:
            return []
    
    def _rrf_combine(self, bm25_hits, vector_hits, elser_hits, final_size):
        """RRF combination"""
        doc_scores = {}
        rank_constant = 60
        
        for search_type, hits in [('bm25', bm25_hits), ('vector', vector_hits), ('elser', elser_hits)]:
            for rank, hit in enumerate(hits, 1):
                doc_id = hit['_id']
                rrf_score = 1.0 / (rank_constant + rank)
                
                if doc_id in doc_scores:
                    doc_scores[doc_id]['rrf_score'] += rrf_score
                    doc_scores[doc_id]['methods'].append(search_type)
                else:
                    doc_scores[doc_id] = {
                        'rrf_score': rrf_score,
                        'hit': hit,
                        'methods': [search_type]
                    }
        
        sorted_results = sorted(doc_scores.items(), key=lambda x: x[1]['rrf_score'], reverse=True)
        
        final_hits = []
        for doc_id, doc_info in sorted_results[:final_size]:
            hit = doc_info['hit']
            hit['_score'] = doc_info['rrf_score']
            hit['_source']['search_methods'] = doc_info['methods']
            final_hits.append(hit)
            
        return final_hits
    
    def answer_question(self, question: str, mode="hybrid", k: int = 5):
        """RAG pipeline with proper citations"""
        
        # Safety filter
        if self._is_unsafe_question(question):
            return {"answer": "I don't know.", "sources": [], "citations": []}
        
        # Retrieve relevant chunks
        results = self.search_documents(question, mode=mode, top_k=k)
        
        if not results:
            return {"answer": "I don't know.", "sources": [], "citations": []}
        
        # Build context and collect citation info
        context_parts = []
        citations = []
        max_tokens = 1500
        current_tokens = 0
        
        for i, chunk in enumerate(results, 1):
            source = chunk['_source']
            content = source['content']
            
            if not content or len(content.strip()) < 10:
                continue
            
            chunk_tokens = len(content.split()) * 1.33
            
            if current_tokens + chunk_tokens < max_tokens:
                filename = source.get('filename', 'Unknown Document')
                page_num = source.get('page_number', 1)
                
                # Add to context with citation markers
                context_parts.append(
                    f"[Source {i}] From {filename} (page {page_num}):\n{content}"
                )
                current_tokens += chunk_tokens
                
                # Build citation info
                citations.append({
                    "id": i,
                    "title": filename,
                    "page": page_num,
                    "link": self._generate_link(source),
                    "snippet": self._extract_snippet(content, question),
                    "score": round(chunk['_score'], 3),
                    "methods": source.get('search_methods', [])
                })
            else:
                break
        
        if not context_parts:
            return {"answer": "I don't know.", "sources": [], "citations": []}
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Generate answer with citation-aware prompt
        answer = self._generate_answer_with_citations(context, question)
        
        # Build legacy sources format for compatibility
        sources = [
            {
                "title": citation["title"],
                "page": citation["page"],
                "methods": citation["methods"],
                "score": citation["score"]
            }
            for citation in citations[:3]
        ]
        
        return {
            "answer": answer,
            "sources": sources,  # Keep for backward compatibility
            "citations": citations,  # New detailed format
            "mode": mode
        }
    
    def _generate_answer_with_citations(self, context: str, question: str):
        """Generate answer that can reference source numbers"""
        
        prompt = f"""Based on the provided context, answer the question accurately. Use the source numbers [Source 1], [Source 2], etc. when referencing specific information.

If the context doesn't contain relevant information, respond with "I don't know."

Context:
{context}

Question: {question}

Answer:"""

        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            ).to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=300,
                    temperature=0.3,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            input_length = inputs["input_ids"].shape[1]
            generated_tokens = outputs[0][input_length:]
            answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            return answer.strip()
            
        except Exception as e:
            print(f"Generation error: {e}")
            return "I don't know."
    
    def _extract_snippet(self, content: str, query: str, max_length: int = 200) -> str:
        """Extract relevant snippet from content"""
        if not content:
            return ""
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', content)
        query_words = set(query.lower().split())
        
        best_sentence = ""
        best_score = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
                
            sentence_words = set(sentence.lower().split())
            overlap = len(query_words & sentence_words)
            
            if overlap > best_score:
                best_score = overlap
                best_sentence = sentence
        
        # Fallback to beginning of content
        if not best_sentence:
            best_sentence = content[:max_length].strip()
        
        # Truncate if needed
        if len(best_sentence) > max_length:
            best_sentence = best_sentence[:max_length].rstrip() + "..."
        
        return best_sentence
    
    def _generate_link(self, source_info: dict) -> str:
        """Generate link to document source"""
        filename = source_info.get('filename', '')
        page_num = source_info.get('page_number', 1)
        
        # If you have URLs in your index
        if 'url' in source_info:
            return source_info['url']
        
        # For PDFs, create viewer links
        if filename.endswith('.pdf'):
            return f"./documents/{filename}#page={page_num}"
        
        # For other files
        return f"./documents/{filename}"
    
    def format_response_with_citations(self, result: dict) -> str:
        """Format response with proper citations for display"""
        answer = result['answer']
        citations = result.get('citations', [])
        
        if not citations:
            return answer
        
        # Add citations section
        response = f"{answer}\n\n**Sources:**\n"
        
        for citation in citations:
            response += f"\n**[{citation['id']}] {citation['title']}** (Page {citation['page']})\n"
            response += f"Link: {citation['link']}\n"
            response += f"Snippet: \"{citation['snippet']}\"\n"
            # if citation.get('methods'):
            #     response += f"Retrieved via: {', '.join(citation['methods'])}\n"
        
        return response
    
    # Keep all the existing search methods unchanged
    def search_documents(self, query: str, mode="hybrid", top_k: int = 5):
        if mode == "elser":
            return self._elser_search(query, top_k)
        elif mode == "hybrid":
            return self._hybrid_search(query, top_k)
    
    def _elser_search(self, query: str, top_k: int):
        try:
            search_body = {
                "size": top_k,
                "query": {
                    "text_expansion": {
                        "elser_embedding": {
                            "model_id": self.elser_model_id,
                            "model_text": query
                        }
                    }
                },
                "_source": {"excludes": ["dense_embedding", "elser_embedding"]}
            }
            
            response = self.es_client.search(index=self.index_name, body=search_body)
            return self._extract_hits(response)
        except:
            return []
    
    def _hybrid_search(self, query: str, top_k: int):
        try:
            rrf_size = min(top_k * 3, 20)
            query_embedding = self.sentence_model.encode(query).tolist()
            
            # BM25 Search
            bm25_response = self.es_client.search(
                index=self.index_name,
                body={
                    "size": rrf_size,
                    "query": {
                        "multi_match": {
                            "query": query,
                            "fields": ["content^2", "filename"],
                            "type": "best_fields"
                        }
                    },
                    "_source": {"excludes": ["dense_embedding", "elser_embedding"]}
                }
            )
            
            # Dense Vector Search
            vector_response = self.es_client.search(
                index=self.index_name,
                body={
                    "size": rrf_size,
                    "query": {
                        "script_score": {
                            "query": {"match_all": {}},
                            "script": {
                                "source": "cosineSimilarity(params.query_vector, 'dense_embedding') + 1.0",
                                "params": {"query_vector": query_embedding}
                            }
                        }
                    },
                    "_source": {"excludes": ["dense_embedding", "elser_embedding"]}
                }
            )
            
            # ELSER Search
            elser_response = self.es_client.search(
                index=self.index_name,
                body={
                    "size": rrf_size,
                    "query": {
                        "text_expansion": {
                            "elser_embedding": {
                                "model_id": self.elser_model_id,
                                "model_text": query
                            }
                        }
                    },
                    "_source": {"excludes": ["dense_embedding", "elser_embedding"]}
                }
            )
            
            return self._rrf_combine(
                self._extract_hits(bm25_response),
                self._extract_hits(vector_response),
                self._extract_hits(elser_response),
                top_k
            )
        except:
            return []
    
    def _extract_hits(self, response):
        try:
            if hasattr(response, 'body'):
                return response.body['hits']['hits']
            return response['hits']['hits']
        except:
            return []
    
    def _rrf_combine(self, bm25_hits, vector_hits, elser_hits, final_size):
        doc_scores = {}
        rank_constant = 60
        
        for search_type, hits in [('bm25', bm25_hits), ('vector', vector_hits), ('elser', elser_hits)]:
            for rank, hit in enumerate(hits, 1):
                doc_id = hit['_id']
                rrf_score = 1.0 / (rank_constant + rank)
                
                if doc_id in doc_scores:
                    doc_scores[doc_id]['rrf_score'] += rrf_score
                    doc_scores[doc_id]['methods'].append(search_type)
                else:
                    doc_scores[doc_id] = {
                        'rrf_score': rrf_score,
                        'hit': hit,
                        'methods': [search_type]
                    }
        
        sorted_results = sorted(doc_scores.items(), key=lambda x: x[1]['rrf_score'], reverse=True)
        
        final_hits = []
        for doc_id, doc_info in sorted_results[:final_size]:
            hit = doc_info['hit']
            hit['_score'] = doc_info['rrf_score']
            hit['_source']['search_methods'] = doc_info['methods']
            final_hits.append(hit)
            
        return final_hits

