// A source link also works as a bookmark. Keep the reader out of the demo's
// initial request path, including when the model itself fails to start.
(function loadReader() {
  let loading = false;
  function open() {
    if (loading || !/^#code-[a-z0-9]+$/.test(location.hash)) return;
    loading = true;
    const script = document.createElement('script');
    script.src = '__READER_URL__';
    script.onload = () => removeEventListener('hashchange', open);
    script.onerror = () => {
      loading = false;
      if (location.hash.startsWith('#code-')) {
        history.replaceState(null, '', location.pathname + location.search);
        error(t('源码暂时无法加载，请重试。', 'Could not load the source. Try again.'));
      }
      script.remove();
    };
    document.head.append(script);
  }
  addEventListener('hashchange', open);
  open();
})();
