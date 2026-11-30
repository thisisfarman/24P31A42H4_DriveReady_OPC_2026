
!pip install -q openai

from google.colab import userdata
from openai import OpenAI

client = OpenAI(
    api_key=userdata.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

SYSTEM = """You are a friendly assistant for Sweet Crumbs Home Bakery.

FACTS:
We bake to order.
Orders need 24 hours notice.
All cakes have eggless versions.
Plum cake Rs 500.
Chocolate cake Rs 650.
Cupcake Rs 80.

RULES:
Never promise a delivery time.
If information is unavailable, say
I'll check with the owner.
"""

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    messages=[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Can I get an eggless cake today evening?"}
    ]
)

print(response.choices[0].message.content)
print(response.usage)
