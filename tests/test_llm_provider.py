import unittest
from llm_provider import configured_providers, extract_text, model_for, ProviderError

class MultiProviderTests(unittest.TestCase):
    def test_inferway_is_first_default_and_skips_missing_credentials(self):
        env={"INFERWAY_API_KEY":"i","GEMINI_API_KEY":"g","GROQ_API_KEY":"q","CLOUDFLARE_API_TOKEN":"c","CLOUDFLARE_ACCOUNT_ID":"a","CLOUDFLARE_MODEL":"@cf/example/model"}
        self.assertEqual(configured_providers(env),["inferway","gemini","groq","cloudflare"])
    def test_inferway_model_and_custom_order(self):
        env={"INFERWAY_API_KEY":"i","INFERWAY_MODEL":"inferway/custom-model","ENCEP_PROVIDER_ORDER":"inferway,gemini"}
        self.assertEqual(configured_providers(env),["inferway"])
        self.assertEqual(model_for("inferway",env),"inferway/custom-model")
    def test_cloudflare_requires_account_and_model(self):
        base={"CLOUDFLARE_API_TOKEN":"t","CLOUDFLARE_ACCOUNT_ID":"a"}
        self.assertEqual(configured_providers(base),[])
        self.assertEqual(configured_providers({**base,"CLOUDFLARE_MODEL":"@cf/example/model"}),["cloudflare"])
    def test_review_cloudflare_model(self):
        env={"CLOUDFLARE_API_TOKEN":"t","CLOUDFLARE_ACCOUNT_ID":"a","ENCEP_REVIEW_CLOUDFLARE_MODEL":"@cf/example/reviewer","ENCEP_REVIEW_PROVIDER_ORDER":"cloudflare"}
        self.assertEqual(configured_providers(env,review=True),["cloudflare"])
        self.assertEqual(model_for("cloudflare",env,review=True),"@cf/example/reviewer")
    def test_review_excludes_coding_provider(self):
        env={"GEMINI_API_KEY":"g","GROQ_API_KEY":"q","ENCEP_REVIEW_PROVIDER_ORDER":"gemini,groq"}
        self.assertEqual(configured_providers(env,review=True,exclude_provider="gemini"),["groq"])
        self.assertEqual(configured_providers({"GEMINI_API_KEY":"g"},review=True,exclude_provider="gemini"),[])
    def test_model_override(self):
        self.assertEqual(model_for("groq",{"GROQ_MODEL":"custom/model"}),"custom/model")
    def test_inferway_uses_openai_compatible_response_extraction(self):
        self.assertEqual(extract_text("inferway",{"choices":[{"message":{"content":" Inferway answer "}}]}),"Inferway answer")
    def test_extract_openai(self):
        self.assertEqual(extract_text("groq",{"choices":[{"message":{"content":" valid "}}]}),"valid")
    def test_extract_cloudflare(self):
        self.assertEqual(extract_text("cloudflare",{"result":{"response":"hello"}}),"hello")
    def test_rejects_unknown_and_empty_content(self):
        for payload in ({"choices":[]},{"choices":[{"message":{"content":"  "}}]},{"result":{"response":""}}):
            with self.assertRaises(ProviderError): extract_text("provider",payload)

if __name__=="__main__": unittest.main()
