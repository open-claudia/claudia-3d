// Offers the studio's tools to an agent in the browser (WebMCP). The spec is still moving, so take whichever of the
// three places exists and do nothing without one.
export function offerTools(tools, call) {
  const host = window.toolManager ?? document.modelContext ?? navigator.modelContext;
  if (!host?.registerTool) return false;
  for (const { name, description, inputSchema, outputSchema, readOnly } of tools) {
    const entry = {
      name, description, inputSchema, outputSchema, annotations: { readOnlyHint: readOnly },
      naturalLanguageProperties: { description, inputSchema, outputSchema },   // where the December 2026 draft looks
      execute: args => call(name, args ?? {}),
    };
    const failed = e => console.warn(`WebMCP would not take ${name}:`, e.message);
    try { Promise.resolve(host.registerTool(entry)).catch(failed); } catch (e) { failed(e); }
  }
  return true;
}
