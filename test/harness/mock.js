// Runs in the browser before media/main.js: a stand-in for acquireVsCodeApi that forwards
// messages to the real host-side logic (src/host.js) through the harness server.
(function () {
  if (typeof window === 'undefined') return; // loaded by `node --test`, which runs every file under test/
  var state = null;
  var api = {
    postMessage: function (msg) {
      fetch('/rpc', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(msg) }).then(function (res) {
        var reader = res.body.getReader();
        var dec = new TextDecoder();
        var buf = '';
        function pump() {
          return reader.read().then(function (r) {
            if (r.value) buf += dec.decode(r.value, { stream: !r.done });
            var i;
            while ((i = buf.indexOf('\n')) >= 0) {
              var line = buf.slice(0, i); buf = buf.slice(i + 1);
              if (line) deliver(JSON.parse(line));
            }
            if (!r.done) return pump();
            return undefined;
          });
        }
        return pump();
      });
    },
    getState: function () { return state; },
    setState: function (s) { state = s; },
  };
  function deliver(m) {
    if (m.type === 'clipboard') {
      var done = function () { window.dispatchEvent(new MessageEvent('message', { data: { type: 'copied', id: m.id, format: m.format } })); };
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(m.text).then(done, done); else done();
      return;
    }
    window.dispatchEvent(new MessageEvent('message', { data: m }));
  }
  window.acquireVsCodeApi = function () { return api; };
})();
