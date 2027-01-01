"""SSH helper: python sshx.py <command>  -> runs on user@192.168.50.180, prints stdout/stderr.
Requires: pip install --user paramiko. Run with the interpreter that has paramiko (e.g. python3.11)."""
import sys, paramiko

HOST, USER, PW = "192.168.50.180", "user", "password"

def run(cmd, timeout=300):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=PW, timeout=20,
              look_for_keys=False, allow_agent=False)
    chan = c.get_transport().open_session()
    chan.settimeout(timeout)
    chan.exec_command("bash -lc " + _q(cmd))
    out = b""
    err = b""
    while True:
        if chan.recv_ready():
            out += chan.recv(65536)
        if chan.recv_stderr_ready():
            err += chan.recv_stderr(65536)
        if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
            break
    out += chan.recv(1048576)
    err += chan.recv_stderr(1048576)
    rc = chan.recv_exit_status()
    sys.stdout.write(out.decode("utf-8", "replace"))
    if err:
        sys.stderr.write("\n[stderr]\n" + err.decode("utf-8", "replace"))
    sys.stdout.write("\n[exit %d]\n" % rc)
    c.close()
    return rc

def _q(s):
    return "'" + s.replace("'", "'\\''") + "'"

def put(local, remote):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=PW, look_for_keys=False, allow_agent=False)
    c.open_sftp().put(local, remote)
    c.close()

if __name__ == "__main__":
    sys.exit(run(" ".join(sys.argv[1:])))
