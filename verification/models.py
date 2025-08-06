from django.db import models

# Create your models here.
class VerificationResult(models.Model):
	timestamp = models.DateTimeField(auto_now_add=True)
	success = models.BooleanField()
	confidence = models.FloatField()
	identity = models.CharField(max_length=100, null=True, blank=True)
	match_score = models.FloatField()
	error_message = models.TextField(null=True, blank=True)
	ip_address = models.GenericIPAddressField(null=True, blank=True)

	class Meta:
		verbose_name = "Verification Result"
		verbose_name_plural = "Verification Results"
		ordering = ['-timestamp']

	def __str__(self):
		return f"VerificationResult(success={self.success}, identity={self.identity}, timestamp={self.timestamp})"