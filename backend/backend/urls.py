from django.http import HttpResponse
from django.urls import path
from django.views.decorators.http import require_GET


@require_GET
def hello(request):
    return HttpResponse("Hello world!", content_type="text/plain; charset=utf-8")


urlpatterns = [
    path("hello", hello, name="hello"),
]
