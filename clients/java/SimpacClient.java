import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Zero-dependency Java 11+ client for Simpac.
 *
 * Drives any standalone `simpac` executable (Linux/macOS/Windows) or `python -m simpac`
 * over the NDJSON stdio MCP protocol without external Maven/Gradle dependencies.
 */
public class SimpacClient implements AutoCloseable {
    private final Process process;
    private final BufferedWriter stdin;
    private final BufferedReader stdout;
    private final AtomicInteger nextId = new AtomicInteger(1);

    public SimpacClient(String dbPath) throws IOException {
        this("simpac", List.of(), dbPath);
    }

    public SimpacClient(String binary, List<String> argsPrefix, String dbPath) throws IOException {
        List<String> cmd = new ArrayList<>();
        cmd.add(binary);
        cmd.addAll(argsPrefix);
        cmd.add("mcp");
        cmd.add(dbPath);

        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.redirectError(ProcessBuilder.Redirect.INHERIT);
        this.process = pb.start();
        this.stdin = new BufferedWriter(new OutputStreamWriter(process.getOutputStream(), StandardCharsets.UTF_8));
        this.stdout = new BufferedReader(new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8));

        // Perform MCP handshake
        sendRaw("{\"jsonrpc\":\"2.0\",\"id\":" + nextId.getAndIncrement()
                + ",\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-03-26\"}}");
        readLineStrict();
        sendRaw("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\",\"params\":{}}");
    }

    public String callTool(String toolName, String jsonArgumentsObject) throws IOException {
        int id = nextId.getAndIncrement();
        String payload = "{\"jsonrpc\":\"2.0\",\"id\":" + id
                + ",\"method\":\"tools/call\",\"params\":{\"name\":\""
                + escapeJson(toolName) + "\",\"arguments\":" + jsonArgumentsObject + "}}";
        sendRaw(payload);
        return readLineStrict();
    }

    public String record(String text, String scope) throws IOException {
        String args = "{\"text\":\"" + escapeJson(text) + "\",\"scope\":\"" + escapeJson(scope) + "\"}";
        return callTool("memory_record", args);
    }

    public String recall(String query, String scope, int budgetTokens) throws IOException {
        String args = "{\"query\":\"" + escapeJson(query) + "\",\"scope\":\"" + escapeJson(scope)
                + "\",\"budget_tokens\":" + budgetTokens + "}";
        return callTool("memory_recall", args);
    }

    public String status() throws IOException {
        return callTool("memory_status", "{}");
    }

    private synchronized void sendRaw(String line) throws IOException {
        stdin.write(line);
        stdin.write("\n");
        stdin.flush();
    }

    private synchronized String readLineStrict() throws IOException {
        String line = stdout.readLine();
        if (line == null) {
            throw new IOException("Simpac process closed stdout unexpectedly.");
        }
        return line;
    }

    private static String escapeJson(String s) {
        return s.replace("\\", "\\\\")
                .replace("\"", "\\\"")
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t");
    }

    @Override
    public void close() throws IOException {
        try {
            stdin.close();
        } finally {
            process.destroy();
        }
    }

    public static void main(String[] args) throws Exception {
        String db = args.length > 0 ? args[0] : ":memory:";
        String binary = args.length > 1 ? args[1] : "simpac";
        try (SimpacClient client = new SimpacClient(binary, List.of(), db)) {
            System.out.println("Recorded: " + client.record("Java client connected to Simpac.", "java"));
            System.out.println("Recalled: " + client.recall("Java client", "java", 1200));
            System.out.println("Status:   " + client.status());
        }
    }
}
