#!/usr/bin/env python3

import sys
from src.nameagent.main_agent import ChatAgent

def main():
    """Main entry point for the AI agent examples project"""
    print("🤖 AI Agent Examples - Chat Agent")
    print("=" * 40)
    
    # Check for command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == '--ui':
            agent = ChatAgent()
            agent.launch_ui()
        elif sys.argv[1] == '--playground':
            # Import and run playground UI
            from src.nameagent.playground import NameAgentPlayground
            playground = NameAgentPlayground()
            playground.run_console_playground()
        elif sys.argv[1] == '--help':
            print_help()
        else:
            print(f"Unknown argument: {sys.argv[1]}")
            print_help()
    else:
        agent = ChatAgent()
        agent.run_interactive()

def print_help():
    """Print help information"""
    print("Usage: python main.py [OPTIONS]")
    print("")
    print("Options:")
    print("  (no args)      Run interactive chat mode")
    print("  --ui           Launch web UI (requires ag-ui)")
    print("  --playground   Launch playground interface")
    print("  --help         Show this help message")
    print("")
    print("Examples:")
    print("  python main.py                 # Interactive chat")
    print("  python main.py --playground    # Web playground UI")
    print("  python main.py --ui            # Alternative web UI")

if __name__ == "__main__":
    main()