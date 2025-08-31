import { Box, Text } from '@chakra-ui/react';

interface ChatMessageProps {
  message: string;
  isUser: boolean;
}

export const ChatMessage = ({ message, isUser }: ChatMessageProps) => {
  return (
    <Box
      bg={isUser ? 'blue.100' : 'gray.100'}
      p={3}
      borderRadius="lg"
      maxW="70%"
      ml={isUser ? 'auto' : '0'}
      mr={isUser ? '0' : 'auto'}
      mb={2}
    >
      <Text>{message}</Text>
    </Box>
  );
};
