# AI Chatbot with Claude Integration

A real-time chat application built with React and Python FastAPI, integrating Claude AI using the Model Context Protocol (MCP). The application features a modern UI, WebSocket-based communication, and seamless AI interactions.

## Features

- Real-time chat interface using WebSocket
- Integration with Claude AI model
- Modern, responsive UI built with React and Chakra UI
- Robust backend with FastAPI
- MCP (Model Context Protocol) implementation
- Automatic reconnection handling
- Clean and intuitive user experience

## Tech Stack

### Frontend
- React with TypeScript
- Vite for build tooling
- Chakra UI for components
- WebSocket for real-time communication

### Backend
- Python 3.9+
- FastAPI for API framework
- WebSockets for real-time communication
- Anthropic's Claude API
- Langchain for AI interactions

## Prerequisites

- Node.js 16+
- Python 3.9+
- Docker and Docker Compose (for deployment)
- Anthropic API key

## Getting Started

### Environment Setup

1. Clone the repository:
```bash
git clone https://github.com/chandramgc/ai-chatbot.git
cd ai-chatbot
```

2. Set up the backend:
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
cd backend
pip install -r requirements.txt

# Create .env file
cp .env.example .env
# Edit .env and add your Anthropic API key
```

3. Set up the frontend:
```bash
cd frontend
npm install
```

### Running the Application

1. Start the backend server:
```bash
# From the project root
cd backend
source ../venv/bin/activate
cd src
python -m uvicorn app.main:app --reload
```
The backend will be available at http://localhost:8000

2. Start the frontend development server:
```bash
# From the project root
cd frontend
npm run dev
```
The frontend will be available at http://localhost:5173

### Stopping the Application

1. To stop the frontend development server:
   - Press `Ctrl + C` in the terminal running the frontend

2. To stop the backend server:
   - Press `Ctrl + C` in the terminal running the backend
   - Deactivate the virtual environment: `deactivate`

## Deployment

### Using Docker

1. Build and run using Docker Compose:
```bash
docker-compose up --build
```

2. To stop the containers:
```bash
docker-compose down
```

### Manual Deployment

#### Backend Deployment
1. Install production dependencies:
```bash
pip install -r requirements.txt
```

2. Run with a production ASGI server:
```bash
gunicorn app.main:app -k uvicorn.workers.UvicornWorker -w 4 -b 0.0.0.0:8000
```

#### Frontend Deployment
1. Build the frontend:
```bash
cd frontend
npm run build
```

2. Serve the built files using Nginx or any static file server

## Project Structure

```
ai-chatbot/
├── backend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── main.py          # Main FastAPI application
│   │   │   └── __init__.py
│   │   └── tests/               # Backend tests
│   ├── .env.example             # Example environment variables
│   └── requirements.txt         # Python dependencies
├── frontend/
│   ├── src/
│   │   ├── components/          # React components
│   │   │   ├── ChatInterface.tsx
│   │   │   └── ChatMessage.tsx
│   │   ├── App.tsx             # Main React component
│   │   └── main.tsx            # Entry point
│   ├── package.json            # Node.js dependencies
│   └── vite.config.ts          # Vite configuration
└── docker-compose.yml          # Docker composition
```

## API Documentation

The backend API documentation is available at:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## WebSocket Protocol

The application uses a simple WebSocket protocol for real-time communication:

### Client to Server Messages
```typescript
{
  type: "user_message",
  content: string
}
```

### Server to Client Messages
```typescript
{
  type: "assistant_message",
  content: string
}
```

## Environment Variables

### Backend (.env)
- `ANTHROPIC_API_KEY`: Your Anthropic API key
- `HOST`: Server host (default: 0.0.0.0)
- `PORT`: Server port (default: 8000)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [FastAPI](https://fastapi.tiangolo.com/)
- [React](https://reactjs.org/)
- [Chakra UI](https://chakra-ui.com/)
- [Anthropic Claude](https://www.anthropic.com/)
- [Langchain](https://python.langchain.com/)