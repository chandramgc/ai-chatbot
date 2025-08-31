import { useEffect, useRef, useState } from 'react';
import {
  Box,
  Container,
  Input,
  Button,
  Text,
  Flex,
} from '@chakra-ui/react';
import { ChatMessage } from './ChatMessage';

interface Message {
  content: string;
  isUser: boolean;
}

export const ChatInterface = () => {
  const [messages, setMessages] = useState<Message[]>([]);
  const [inputMessage, setInputMessage] = useState('');
  const [isConnected, setIsConnected] = useState(false);
  const ws = useRef<WebSocket | null>(null);
  const toast = useToast();
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    connectWebSocket();
    return () => {
      ws.current?.close();
    };
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const connectWebSocket = () => {
    ws.current = new WebSocket('ws://localhost:8000/ws');

    ws.current.onopen = () => {
      setIsConnected(true);
      toast({
        title: 'Connected to chat server',
        status: 'success',
        duration: 2000,
      });
    };

    ws.current.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.type === 'assistant_message') {
        setMessages((prev) => [...prev, { content: data.content, isUser: false }]);
      }
    };

    ws.current.onclose = () => {
      setIsConnected(false);
      toast({
        title: 'Disconnected from chat server',
        status: 'error',
        duration: 2000,
      });
      // Attempt to reconnect after 3 seconds
      setTimeout(connectWebSocket, 3000);
    };

    ws.current.onerror = (error) => {
      console.error('WebSocket error:', error);
      toast({
        title: 'Connection error',
        status: 'error',
        duration: 2000,
      });
    };
  };

  const sendMessage = () => {
    if (!inputMessage.trim() || !ws.current) return;

    const message = {
      type: 'user_message',
      content: inputMessage,
    };

    ws.current.send(JSON.stringify(message));
    setMessages((prev) => [...prev, { content: inputMessage, isUser: true }]);
    setInputMessage('');
  };

  const handleKeyPress = (event: React.KeyboardEvent) => {
    if (event.key === 'Enter') {
      sendMessage();
    }
  };

  return (
    <Container maxW="container.md" h="100vh" py={4}>
      <Flex direction="column" h="100%" gap={4}>
        <Box
          flex={1}
          w="100%"
          overflowY="auto"
          borderWidth={1}
          borderRadius="lg"
          p={4}
        >
          {messages.map((message, index) => (
            <ChatMessage
              key={index}
              message={message.content}
              isUser={message.isUser}
            />
          ))}
          <div ref={messagesEndRef} />
        </Box>
        <Flex gap={2}>
          <Input
            value={inputMessage}
            onChange={(e) => setInputMessage(e.target.value)}
            onKeyPress={handleKeyPress}
            placeholder="Type your message..."
            disabled={!isConnected}
          />
          <Button
            colorScheme="blue"
            onClick={sendMessage}
            disabled={!isConnected}
          >
            Send
          </Button>
        </Flex>
        <Text
          fontSize="sm"
          color={isConnected ? 'green.500' : 'red.500'}
        >
          {isConnected ? 'Connected' : 'Disconnected'}
        </Text>
      </Flex>
    </Container>
  );
};
