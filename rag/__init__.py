# On networks with an HTTPS filter (such as NetFree), Python 3.13 rejects the filter's certificate
# ("Basic Constraints of CA cert not marked critical"), so downloading the embedding model and calling
# the Claude API fail. If the optional `truststore` package is installed (pip install truststore),
# use the Windows / macOS certificate store instead, which already trusts the filter's certificate.
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass
