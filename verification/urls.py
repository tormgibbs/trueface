from django.urls import path
from .views import (
  HealthCheckView, 
  FaceVerificationView,
  FaceVerificationDebugView,
  VerificationHistoryView,
  api_root
)

app_name = 'verification'

urlpatterns = [
	path('', api_root, name='api_root'),
	path('health/', HealthCheckView.as_view(), name='health_check'),
	path('verify/', FaceVerificationView.as_view(), name='verify_face'),
	path('verify-debug/', FaceVerificationDebugView.as_view(), name='debug_verify_face'),
	path('history/', VerificationHistoryView.as_view(), name='verification_history'),
]