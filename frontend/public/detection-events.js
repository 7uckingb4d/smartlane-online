(() => {
  const MAX_DETECTIONS = 10;

  async function loadRecent() {
    const response = await window.smartLaneSession.authenticatedFetch(
      '/api/v1/detection-events/recent',
    );
    const body = await response.json();
    if (!response.ok) {
      throw new Error(
        body.detail || `Could not load recent detections (HTTP ${response.status}).`,
      );
    }
    if (!Array.isArray(body) || body.length > MAX_DETECTIONS) {
      throw new Error('The recent-detections response is invalid.');
    }
    return body;
  }

  function useRecentDetections(refreshIntervalMs = 10000) {
    const [detections, setDetections] = React.useState([]);
    const [loading, setLoading] = React.useState(true);
    const [error, setError] = React.useState('');

    React.useEffect(() => {
      let isMounted = true;
      let timer = null;

      async function refresh() {
        try {
          const nextDetections = await loadRecent();
          if (!isMounted) return;
          setDetections(nextDetections);
          setError('');
        } catch (requestError) {
          console.error(requestError);
          if (isMounted) setError(requestError.message);
        } finally {
          if (isMounted) {
            setLoading(false);
            timer = window.setTimeout(refresh, refreshIntervalMs);
          }
        }
      }

      refresh();
      return () => {
        isMounted = false;
        if (timer !== null) window.clearTimeout(timer);
      };
    }, [refreshIntervalMs]);

    return { detections, loading, error };
  }

  function formatTime(timestamp) {
    const date = new Date(timestamp);
    if (!Number.isFinite(date.getTime())) return 'Time unavailable';
    return new Intl.DateTimeFormat('en-PH', {
      timeZone: 'Asia/Manila',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false,
    }).format(date);
  }

  window.smartLaneDetectionEvents = { loadRecent, useRecentDetections, formatTime };
})();
