import os
from django.conf import settings
from keras_facenet import FaceNet
import numpy as np
import cv2 as cv
from scipy.spatial.distance import cosine
from mtcnn import MTCNN
from django.core.exceptions import ImproperlyConfigured


class FaceVerificationService:
	
	_instance = None
	__initialized = False

	def __new__(cls):
		if cls._instance is None:
				cls._instance = super(FaceVerificationService, cls).__new__(cls)
		return cls._instance

	def __init__(self):
		if not self.__initialized:
			embeddings_path = getattr(settings, 'FACE_EMBEDDINGS_PATH', 'faces_embeddings_done_4classes.npz')
			self.similarity_threshold = getattr(settings, 'FACE_SIMILARITY_THRESHOLD', 0.5)

			try:
				self.detector = MTCNN()
				self.embedder = FaceNet()
			
				if not os.path.exists(embeddings_path):
					raise ImproperlyConfigured(f"Embeddings file not found: {embeddings_path}")
				
				data = np.load(embeddings_path)
				self.known_embeddings = data['arr_0']
				self.known_names = data['arr_1']

				print(f"Loaded {len(self.known_names)} faces for verification")
				self.__initialized = True

			except Exception as e:
				raise ImproperlyConfigured(f"Error initializing FaceVerificationService: {str(e)}")

	def extract_face(self, image):
		rgb_image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
		
		# Detect faces
		results = self.detector.detect_faces(rgb_image)
		
		if not results:
			raise ValueError("No face detected in the image")
		
		# Extract the bounding box
		x, y, w, h = results[0]['box']
		x, y = abs(x), abs(y)
		
		# Extract face region
		face = rgb_image[y:y+h, x:x+w]
		
		# Resize to required size
		face_resized = cv.resize(face, (200, 200))
		
		return face_resized
	
	def get_embedding(self, face_pixels):
		"""Get embedding from face pixels"""
		face_pixels = face_pixels.astype('float32')
		face_pixels = np.expand_dims(face_pixels, axis=0)
		embedding = self.embedder.embeddings(face_pixels)
		return embedding[0]
	
	def verify_face(self, image):
		"""Verify a face against the known embeddings"""
		try:
			# Extract face
			face = self.extract_face(image)
			
			# Get embedding
			embedding = self.get_embedding(face)
			
			# Calculate similarity with all known embeddings
			similarities = []
			for known_embedding in self.known_embeddings:
				similarity = 1 - cosine(embedding, known_embedding)
				similarities.append(similarity)
			
			# Find the best match
			best_match_index = np.argmax(similarities)
			best_match_score = similarities[best_match_index]
			
			# Check if the similarity is above threshold
			success = best_match_score > self.similarity_threshold
			
			result = {
				'success': success,
				'confidence': float(best_match_score),
				'identity': str(self.known_names[best_match_index]) if success else None,
				'match_score': float(best_match_score)
			}
			
			return result
				
		except Exception as e:
			return {
				'success': False,
				'error': str(e),
				'confidence': 0.0,
				'identity': None,
				'match_score': 0.0
			}
