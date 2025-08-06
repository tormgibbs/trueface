import os
import numpy as np
import cv2 as cv
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser, FormParser
from django.conf import settings
from .services import FaceVerificationService
from .serializers import (
	FaceVerificationRequestSerializer, 
	FaceVerificationResponseSerializer,
	VerificationResultSerializer
)
from .models import VerificationResult
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework.reverse import reverse

@api_view(['GET'])
def api_root(request, format=None):
	return Response({
		'health': reverse('verification:health_check', request=request, format=format),
		'verify': reverse('verification:verify_face', request=request, format=format),
		'verify_debug': reverse('verification:debug_verify_face', request=request, format=format),
		'history': reverse('verification:verification_history', request=request, format=format),
	})

class HealthCheckView(APIView):
	def get(self, request):
		return Response({
			'status': 'ok',
			'message': 'Face verification API is running'
		})

class FaceVerificationView(APIView):
	"""Face verification endpoint"""
	parser_classes = [MultiPartParser, FormParser]
		
	def post(self, request):
		# Validate request data
		serializer = FaceVerificationRequestSerializer(data=request.data)
		if not serializer.is_valid():
				return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
		
		try:
			# Get the uploaded image
			image_file = serializer.validated_data['image']
			
			# Convert image to OpenCV format
			image_bytes = image_file.read()
			nparr = np.frombuffer(image_bytes, np.uint8)
			image = cv.imdecode(nparr, cv.IMREAD_COLOR)
			
			if image is None:
				return Response({
					'verification_successful': False,
					'error': 'Invalid image format'
				}, status=status.HTTP_400_BAD_REQUEST)
				
			# Get face verification service
			verifier = FaceVerificationService()
				
			# Verify face
			result = verifier.verify_face(image)
				
			# Log the result
			self._log_verification_result(request, result)
				
			# Return response
			response_serializer = FaceVerificationResponseSerializer(data=result)
			response_serializer.is_valid()
			
			return Response(response_serializer.data)
					
		except Exception as e:
			error_result = {
				'verification_successful': False,
				'error': str(e),
				'confidence': 0.0,
				'identity': None,
				'matching_score': '0.00'
			}
					
			# Log the error result
			self._log_verification_result(request, error_result)
			
			return Response(error_result, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
	
	def _log_verification_result(self, request, result):
		try:
			VerificationResult.objects.create(
				verification_successful=result.get('verification_successful', False),
				confidence=result.get('confidence', 0.0),
				identity=result.get('identity'),
				matching_score=result.get('matching_score', 0.0),
				error_message=result.get('error'),
				ip_address=self._get_client_ip(request)
			)
		except Exception as e:
			print(f"Failed to log verification result: {e}")
	
	def _get_client_ip(self, request):
		x_forwarded_for = request.META.get('HTTP_X_FORWARDED_FOR')
		if x_forwarded_for:
			ip = x_forwarded_for.split(',')[0]
		else:
			ip = request.META.get('REMOTE_ADDR')
		return ip

class FaceVerificationDebugView(FaceVerificationView):
	def post(self, request):
		# Validate request data
		serializer = FaceVerificationRequestSerializer(data=request.data)
		if not serializer.is_valid():
				return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
			
		try:
			# Get the uploaded image
			image_file = serializer.validated_data['image']
			
			# Convert image to OpenCV format
			image_bytes = image_file.read()
			nparr = np.frombuffer(image_bytes, np.uint8)
			image = cv.imdecode(nparr, cv.IMREAD_COLOR)
				
			if image is None:
				return Response({
					'verification_successful': False,
					'error': 'Invalid image format'
				}, status=status.HTTP_400_BAD_REQUEST)
				
			# Save received image for debugging
			debug_dir = os.path.join(settings.MEDIA_ROOT, 'debug')
			os.makedirs(debug_dir, exist_ok=True)
			debug_path = os.path.join(debug_dir, 'received_image.jpg')
			cv.imwrite(debug_path, image)
				
			# Get face verification service
			verifier = FaceVerificationService()
			
			# Verify face
			result = verifier.verify_face(image)
			result['debug_image_saved'] = debug_path
				
			# Log the result
			self._log_verification_result(request, result)
			
			return Response(result)
				
		except Exception as e:
			error_result = {
				'verification_successful': False,
				'error': str(e),
				'confidence': 0.0,
				'identity': None,
				'matching_score': '0.00'
			}
				
		# Log the error result
		self._log_verification_result(request, error_result)
		
		return Response(error_result, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

class VerificationHistoryView(APIView):		
	def get(self, request):
		results = VerificationResult.objects.all()[:50]
		serializer = VerificationResultSerializer(results, many=True)
		return Response(serializer.data)