from django.db import models


class AnalyzedResults(models.Model) : 
    Image = models.ImageField(upload_to="LeafImage/",default=None)
    DiseaseName = models.CharField(max_length=150)
    ConfidenceScore = models.FloatField()
    Preventions = models.TextField()
# Create your models here.
