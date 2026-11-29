# W10b: where does one PathBank PWML export spend its time? Read-only (READ ONLY session, nothing saved).
# Run with: export_pathbank_pwml.py --script scripts/webserver/pathbank_pwml_profile.rb --pw PWxxxxxx
# (or cache:PWxxxxxx to wrap the export in ActiveRecord's query cache)
require 'json'
c = ActiveRecord::Base.connection
c.execute("SET SESSION TRANSACTION READ ONLY")
t = Time.now; 20.times { c.select_value("SELECT 1") }
rtt = ((Time.now - t) / 20.0)
File.read("/work/ids.txt").split.each do |tok|
  cached = tok.start_with?("cache:")  # "cache:PW002048" = with the ActiveRecord query cache on
  pw = tok.sub("cache:", "")
  n = 0; sql = 0.0; per = Hash.new { |h, k| h[k] = [0, 0.0] }
  sub = ActiveSupport::Notifications.subscribe("sql.active_record") do |*a|
    e = ActiveSupport::Notifications::Event.new(*a)
    n += 1; sql += e.duration / 1000.0
    tbl = (e.payload[:sql][/FROM `?(\w+)`?/i, 1] || "other")
    per[tbl][0] += 1; per[tbl][1] += e.duration / 1000.0
  end
  t0 = Time.now
  xml = nil
  run = lambda { xml = SuperPathwayVisualization.find_by_pw_id(pw).to_pwml }
  cached ? ActiveRecord::Base.cache(&run) : run.call
  total = Time.now - t0
  ActiveSupport::Notifications.unsubscribe(sub)
  top = per.sort_by { |_, v| -v[1] }.first(6).map { |k, v| [k, v[0], v[1].round(1)] }
  puts "PWPROF " + { pw: pw, query_cache: cached, bytes: xml.bytesize, total_s: total.round(1), queries: n, sql_s: sql.round(1),
                     ruby_s: (total - sql).round(1), select1_rtt_ms: (rtt * 1000).round(1), top_tables: top }.to_json
end
