# Model Context Protocol (MCP) — Overview

The Model Context Protocol is an open standard that lets AI assistants connect to external tools, data sources, and prompts through a uniform interface. A host application (such as Claude Desktop) discovers MCP servers, lists their capabilities, and invokes them on the user's behalf.

## Primitives

MCP servers expose three primitives:

- **Tools** — functions the model can call to take actions or fetch dynamic data. Tools have a JSON schema describing their inputs and a structured return value.
- **Resources** — read-only content addressed by URI (for example `docs://list`). Resources are well suited to documents, configuration, or any reference material the model should be able to pull on demand.
- **Prompts** — reusable prompt templates that a host can surface as slash-commands or quick actions for the user.

## Transport

A server speaks JSON-RPC 2.0 over either stdio (the most common transport for desktop hosts) or HTTP with Server-Sent Events. The host launches the server as a subprocess and pipes messages over stdin and stdout.

## Why It Matters

Before MCP, every assistant integration was bespoke. With MCP, a single server can be reused across any compatible host, and a single host can talk to any compatible server. This removes a large category of glue code from agentic applications.
