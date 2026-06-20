# Meridian

Meridian is an enterprise-grade LLM Inference Gateway. It serves as an intelligent proxy layer between your applications and upstream LLM providers (like Google Gemini, OpenAI, Anthropic), offering advanced routing, caching, and resiliency features.

## Core Features

- **Multi-Provider Support**: Write code against a single API and transparently route requests to Gemini, OpenAI, or Anthropic models.
- **Complexity-Based Routing**: Dynamically routes prompts to different model tiers (e.g., `flash-lite` vs `pro`) based on calculated reasoning depth and structural complexity to optimize costs.
- **Latency-Aware Load Balancing**: Monitors model performance in real-time and routes to the healthiest, fastest models using an Exponentially Weighted Moving Average (EWMA) tracker.
- **Circuit Breakers & Retries**: Automatically backs off from failing providers and fails-forward to available fallbacks, ensuring high availability.
- **Semantic Caching**: Uses RedisVL to cache semantically similar prompts and responses, dramatically reducing latency and API costs.
- **Rate Limiting**: Per-tenant sliding-window Requests Per Minute (RPM) and Tokens Per Minute (TPM) rate limits.
- **Security Guardrails**: Real-time detection and redaction of PII, plus prompt injection protection for both inputs and outputs.

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Variables**
   Set your provider API keys and database connections in a `.env` file or export them:
   ```bash
   export GOOGLE_API_KEY="your-gemini-key"
   export OPENAI_API_KEY="your-openai-key"
   export ANTHROPIC_API_KEY="your-anthropic-key"
   export REDIS_URL="redis://localhost:6379"
   export DATABASE_URL="postgresql://user:pass@localhost:5432/meridian"
   ```

3. **Run the Server**
   ```bash
   fastapi dev main.py
   ```
