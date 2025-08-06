from rest_framework import serializers
from .models import VerificationResult


class VerificationResultSerializer(serializers.ModelSerializer):
	class Meta:
		model = VerificationResult
		fields = "__all__"
		read_only_fields = ['id', 'timestamp']

class FaceVerificationRequestSerializer(serializers.Serializer):
	image = serializers.ImageField(required=False)
	
	def validate_image(self, value):
		if value.size > 5 * 1024 * 1024:	# Limit image size to 5MB
			raise serializers.ValidationError("Image file too large. Maximum size is 5MB.")
		
		allowed_types = ['image/jpeg', 'image/jpg', 'image/png']
		if value.content_type not in allowed_types:
			raise serializers.ValidationError("Invalid file type. Only JPEG and PNG are allowed.")
		
		return value
	
class FaceVerificationResponseSerializer(serializers.Serializer):
	success = serializers.BooleanField()
	confidence = serializers.FloatField()
	identity = serializers.CharField(allow_null=True)
	match_score = serializers.FloatField()
	error = serializers.CharField(required=False)
