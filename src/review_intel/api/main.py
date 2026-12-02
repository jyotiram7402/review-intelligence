from review_intel.api.app import create_app
from review_intel.logging_config import configure_logging

configure_logging()
app = create_app()
