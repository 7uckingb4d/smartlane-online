(() => {
  const END_PARAMS = { 'Both ends': 'both', 'A / North': 'north', 'B / South': 'south' };

  // Average and maximum wait cards remain samples; the hourly chart uses collected wait events.
  const WAIT_STATS = [
    { label: 'Average wait', value: '18s', note: 'Across both directions', tone: 'green' },
    { label: 'Maximum wait', value: '46s', note: 'Recorded at 10:18', tone: 'yellow' },
  ];

  function toQuery(filters) {
    const params = new URLSearchParams();
    if (filters && filters.from && filters.to) {
      params.set('from', filters.from);
      params.set('to', filters.to);
    }
    if (filters && filters.end) params.set('end', END_PARAMS[filters.end] || 'both');
    return params.toString();
  }

  async function loadSummary(filters) {
    const query = toQuery(filters);
    const response = await window.smartLaneSession.authenticatedFetch(
      `/api/v1/reports/summary${query ? `?${query}` : ''}`,
    );
    const body = await response.json();
    if (!response.ok) {
      throw new Error(body.detail || `Could not load statistics (HTTP ${response.status}).`);
    }
    return body;
  }

  // Loads the summary now and again every refreshIntervalMs (0 = load once per filters change).
  function useSummary(filters, refreshIntervalMs = 0) {
    const [summary, setSummary] = React.useState(null);
    const [error, setError] = React.useState('');
    const key = toQuery(filters);

    React.useEffect(() => {
      let isMounted = true;
      let timer = null;

      async function refresh() {
        try {
          const next = await loadSummary(filters);
          if (!isMounted) return;
          setSummary(next);
          setError('');
        } catch (requestError) {
          console.error(requestError);
          if (isMounted) setError(requestError.message);
        } finally {
          if (isMounted && refreshIntervalMs > 0) {
            timer = window.setTimeout(refresh, refreshIntervalMs);
          }
        }
      }

      refresh();
      return () => {
        isMounted = false;
        if (timer !== null) window.clearTimeout(timer);
      };
    }, [key, refreshIntervalMs]);

    return { summary, error };
  }

  function buildStats(summary, vehiclesLabel, scopeNote) {
    const classified = summary ? summary.two_w + summary.four_w : 0;
    const split = classified
      ? `${Math.round((summary.two_w / classified) * 100)}% : ${Math.round((summary.four_w / classified) * 100)}%`
      : '—';
    return [
      {
        label: vehiclesLabel,
        value: summary ? summary.total_vehicles.toLocaleString('en-US') : '…',
        note: scopeNote,
        tone: 'orange',
      },
      {
        label: '2W : 4W split',
        value: summary ? split : '…',
        note: summary ? `${summary.two_w} 2W / ${summary.four_w} 4W` : '',
        tone: 'blue',
      },
      ...WAIT_STATS,
      {
        label: 'Emergency activations',
        value: summary ? String(summary.emergency_activations).padStart(2, '0') : '…',
        note: 'Simulated events',
        tone: 'red',
      },
    ];
  }

  // Bar chart data: rows for the chart plus an evenly spaced axis (highest first, ending at 0).
  function buildChart(summary) {
    const hourly = summary
      ? summary.hourly.map((row) => ({ hour: row.hour, twoW: row.two_w, fourW: row.four_w }))
      : [];
    const highest = Math.max(0, ...hourly.map((row) => row.twoW + row.fourW));
    const axisMax = Math.max(4, Math.ceil(highest / 4) * 4);
    const axis = [1, 0.75, 0.5, 0.25, 0].map((fraction) => axisMax * fraction);
    return { hourly, axis, axisMax };
  }

  function buildWaitChart(summary) {
    const waits = new Map(
      summary
        ? summary.hourly_wait.map((row) => [row.hour, row.average_seconds])
        : [],
    );
    const hours = new Set([
      ...(summary ? summary.hourly.map((row) => row.hour) : []),
      ...waits.keys(),
    ]);
    const hourly = [...hours]
      .sort()
      .map((hour) => ({ hour, seconds: waits.has(hour) ? waits.get(hour) : null }));
    const highest = Math.max(
      0,
      ...hourly.filter((row) => row.seconds !== null).map((row) => row.seconds),
    );
    const axisMax = Math.max(5, Math.ceil(highest / 5) * 5);
    const axis = [1, 0.75, 0.5, 0.25, 0].map((fraction) => axisMax * fraction);
    return {
      hourly,
      axis,
      axisMax,
      hasData: hourly.some((row) => row.seconds !== null),
    };
  }

  function phtToday() {
    return new Intl.DateTimeFormat('en-CA', { timeZone: 'Asia/Manila' }).format(new Date());
  }

  function describePeak(summary) {
    if (!summary) return 'Loading…';
    if (!summary.peak) return 'No vehicles detected in this period.';
    const { vehicles, hour, two_w_share: share } = summary.peak;
    return `Peak volume: ${vehicles} vehicles at ${hour} · ${share}% classified as 2W`;
  }

  async function downloadExport(filters, type, format) {
    const params = new URLSearchParams(toQuery(filters));
    params.set('type', type);
    params.set('format', format);
    const response = await window.smartLaneSession.authenticatedFetch(
      `/api/v1/reports/export?${params.toString()}`,
    );
    if (!response.ok) {
      let detail = `Could not export (HTTP ${response.status}).`;
      try {
        detail = (await response.json()).detail || detail;
      } catch (ignored) { /* not JSON */ }
      throw new Error(detail);
    }
    const disposition = response.headers.get('Content-Disposition') || '';
    const match = /filename="([^"]+)"/.exec(disposition);
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement('a');
    link.href = url;
    link.download = match ? match[1] : `report.${format}`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  window.smartLaneReportStats = {
    useSummary,
    buildStats,
    buildChart,
    buildWaitChart,
    describePeak,
    downloadExport,
    phtToday,
  };
})();
