"""Generate vulnfix/data/sample_pairs.jsonl — a small set of hand-verified
real Java vulnerable->fixed pairs covering the top high-frequency Java CWEs.

These are the smoke-test training data AND clean demo seeds. The real run uses a
much larger set built from CVEfixes + JavaVFC (see RESEARCH.md). Run:
    python -m vulnfix.data.make_sample
"""
from __future__ import annotations

import json
import os

PAIRS = [
    {
        "cwe": "CWE-89 (SQL Injection)",
        "description": "User input concatenated directly into an SQL query string.",
        "vulnerable": '''public User find(String email) throws SQLException {
    Statement st = conn.createStatement();
    ResultSet rs = st.executeQuery(
        "SELECT * FROM users WHERE email = '" + email + "'");
    return rs.next() ? map(rs) : null;
}''',
        "fixed": '''public User find(String email) throws SQLException {
    PreparedStatement st =
        conn.prepareStatement("SELECT * FROM users WHERE email = ?");
    st.setString(1, email);
    ResultSet rs = st.executeQuery();
    return rs.next() ? map(rs) : null;
}''',
        "explanation": "Replaced the string-concatenated query with a parameterized PreparedStatement so user input is bound as a value and can never alter the query structure.",
    },
    {
        "cwe": "CWE-78 (OS Command Injection)",
        "description": "Untrusted value passed to a shell-interpreted command string.",
        "vulnerable": '''public void ping(String host) throws IOException {
    Runtime.getRuntime().exec("ping -c 1 " + host);
}''',
        "fixed": '''public void ping(String host) throws IOException {
    new ProcessBuilder("ping", "-c", "1", host).start();
}''',
        "explanation": "Used ProcessBuilder with an explicit argument list instead of a shell string, so the host is passed as a single argument and cannot inject extra commands.",
    },
    {
        "cwe": "CWE-22 (Path Traversal)",
        "description": "User-supplied path resolved against a base directory without validation.",
        "vulnerable": '''public byte[] read(String baseDir, String userPath) throws IOException {
    File f = new File(baseDir, userPath);
    return Files.readAllBytes(f.toPath());
}''',
        "fixed": '''public byte[] read(String baseDir, String userPath) throws IOException {
    Path base = Paths.get(baseDir).toRealPath();
    Path target = base.resolve(userPath).normalize();
    if (!target.startsWith(base)) {
        throw new SecurityException("Path traversal attempt: " + userPath);
    }
    return Files.readAllBytes(target);
}''',
        "explanation": "Canonicalized the base directory and normalized the resolved path, then verified the target stays inside the base directory, blocking ../ traversal.",
    },
    {
        "cwe": "CWE-611 (XML External Entity / XXE)",
        "description": "XML parser created with default settings that allow external entities.",
        "vulnerable": '''public Document parse(InputStream input) throws Exception {
    DocumentBuilderFactory dbf = DocumentBuilderFactory.newInstance();
    DocumentBuilder db = dbf.newDocumentBuilder();
    return db.parse(input);
}''',
        "fixed": '''public Document parse(InputStream input) throws Exception {
    DocumentBuilderFactory dbf = DocumentBuilderFactory.newInstance();
    dbf.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
    dbf.setFeature("http://xml.org/sax/features/external-general-entities", false);
    dbf.setFeature("http://xml.org/sax/features/external-parameter-entities", false);
    dbf.setXIncludeAware(false);
    dbf.setExpandEntityReferences(false);
    DocumentBuilder db = dbf.newDocumentBuilder();
    return db.parse(input);
}''',
        "explanation": "Disabled DOCTYPE declarations and external entity resolution on the parser factory, preventing XXE attacks while still parsing well-formed XML.",
    },
    {
        "cwe": "CWE-327 (Use of a Broken or Risky Cryptographic Algorithm)",
        "description": "Password hashed with MD5, an algorithm unsuitable for password storage.",
        "vulnerable": '''public byte[] hashPassword(String password) throws Exception {
    MessageDigest md = MessageDigest.getInstance("MD5");
    return md.digest(password.getBytes(StandardCharsets.UTF_8));
}''',
        "fixed": '''public byte[] hashPassword(String password) throws Exception {
    byte[] salt = new byte[16];
    new SecureRandom().nextBytes(salt);
    KeySpec spec = new PBEKeySpec(password.toCharArray(), salt, 210_000, 256);
    SecretKeyFactory f = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256");
    return f.generateSecret(spec).getEncoded();
}''',
        "explanation": "Replaced the broken MD5 hash with salted PBKDF2-HMAC-SHA256 using a high iteration count, an algorithm designed for secure password storage.",
    },
    {
        "cwe": "CWE-330 (Use of Insufficiently Random Values)",
        "description": "Security token generated with java.util.Random, which is predictable.",
        "vulnerable": '''public String newToken() {
    return Long.toString(new Random().nextLong());
}''',
        "fixed": '''public String newToken() {
    byte[] bytes = new byte[32];
    new SecureRandom().nextBytes(bytes);
    return Base64.getUrlEncoder().withoutPadding().encodeToString(bytes);
}''',
        "explanation": "Used SecureRandom instead of java.util.Random so generated tokens are cryptographically unpredictable.",
    },
    {
        "cwe": "CWE-295 (Improper Certificate Validation)",
        "description": "Custom TrustManager that accepts all certificates, disabling TLS validation.",
        "vulnerable": '''public SSLContext context() throws Exception {
    TrustManager[] trustAll = new TrustManager[]{ new X509TrustManager() {
        public void checkClientTrusted(X509Certificate[] c, String a) {}
        public void checkServerTrusted(X509Certificate[] c, String a) {}
        public X509Certificate[] getAcceptedIssuers() { return new X509Certificate[0]; }
    }};
    SSLContext ctx = SSLContext.getInstance("TLS");
    ctx.init(null, trustAll, new SecureRandom());
    return ctx;
}''',
        "fixed": '''public SSLContext context() throws Exception {
    // Use the JVM's default trust managers so server certificates are validated.
    SSLContext ctx = SSLContext.getInstance("TLS");
    ctx.init(null, null, new SecureRandom());
    return ctx;
}''',
        "explanation": "Removed the trust-all TrustManager and used the platform default trust store, restoring proper certificate chain validation.",
    },
    {
        "cwe": "CWE-502 (Deserialization of Untrusted Data)",
        "description": "Untrusted bytes deserialized with ObjectInputStream without class filtering.",
        "vulnerable": '''public Object load(InputStream input) throws Exception {
    ObjectInputStream ois = new ObjectInputStream(input);
    return ois.readObject();
}''',
        "fixed": '''private static final Set<String> ALLOWED =
    Set.of("com.example.Account", "com.example.Profile");

public Object load(InputStream input) throws Exception {
    ObjectInputStream ois = new ObjectInputStream(input) {
        @Override
        protected Class<?> resolveClass(ObjectStreamClass desc)
                throws IOException, ClassNotFoundException {
            if (!ALLOWED.contains(desc.getName())) {
                throw new InvalidClassException("Unauthorized class", desc.getName());
            }
            return super.resolveClass(desc);
        }
    };
    return ois.readObject();
}''',
        "explanation": "Added a resolveClass allow-list so only expected classes can be deserialized, mitigating insecure-deserialization gadget-chain attacks.",
    },
]


def main():
    out = os.path.join(os.path.dirname(__file__), "sample_pairs.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for p in PAIRS:
            f.write(json.dumps(p) + "\n")
    print(f"Wrote {len(PAIRS)} pairs -> {out}")


if __name__ == "__main__":
    main()
