from django.urls import path
from . import views

urlpatterns = [
    path("",views.Test),
    path("Analyze/",views.Analyze),
]

