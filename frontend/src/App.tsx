import { ChakraProvider } from '@chakra-ui/react';
import { ChatInterface } from './components/ChatInterface';

export default function App() {
  return (
    <ChakraProvider resetCSS>
      <ChatInterface />
    </ChakraProvider>
  )
}
