from mahayojanamitra.app.ai_module.data_ingestion import clean_filename

def test_marathi_filename_is_accepted():
    assert clean_filename("शासन.pdf") == "शासन.pdf"